use crate::{
    mixers::{HIDDEN, KV_WIDTH, Mixer, MixerState, rms_norm, sigmoid, silu, softplus},
    weights::{Linear, Matrix, Weights},
};
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::sync::{Arc, OnceLock};

#[cfg(any(windows, target_os = "linux"))]
mod device;

pub const VOCAB: usize = 131_072;
const INPUT: usize = 14;
const RECURRENT: usize = 24;
const OUTPUT: usize = 14;
const COND: usize = 256;
const RANK: usize = 256;
pub const MAX_LOOPS: usize = 4;

#[derive(Deserialize)]
pub struct Config {
    model_type: String,
    hidden_size: usize,
    vocab_size: usize,
    n_input_layers: usize,
    n_recurrent_layers: usize,
    n_output_layers: usize,
    layer_types: Vec<String>,
}

struct Layer<'a> {
    norm: Vec<f32>,
    mixer: Mixer<'a>,
    heads: Option<Heads<'a>>,
}

struct Heads<'a> {
    gamma: Linear<'a>,
    beta: Linear<'a>,
    gate: Linear<'a>,
    adapter_gate: Linear<'a>,
    up: Linear<'a>,
    down: Linear<'a>,
}

impl<'a> Heads<'a> {
    fn load(w: &Weights<'a>, name: &str) -> Result<Self> {
        let linear =
            |key, input, output, bias| w.linear(&format!("{name}.{key}"), input, output, bias);
        Ok(Self {
            gamma: linear("gamma_head", COND, HIDDEN, true)?,
            beta: linear("beta_head", COND, HIDDEN, true)?,
            gate: linear("gate_head", COND, HIDDEN, true)?,
            adapter_gate: linear("adapter_gate", COND, RANK, true)?,
            up: linear("up_proj", RANK, HIDDEN, false)?,
            down: linear("down_proj", HIDDEN, RANK, false)?,
        })
    }
}

struct Modulation {
    scale: Vec<f32>,
    shift: Vec<f32>,
    output_gate: Vec<f32>,
    adapter_gate: Vec<f32>,
}

impl Layer<'_> {
    fn run(
        &self,
        input: Vec<f32>,
        state: &mut MixerState,
        modulation: Option<&Modulation>,
    ) -> Result<Vec<f32>> {
        let mut hidden = rms_norm(&input, &self.norm);
        if let (Some(heads), Some(m)) = (&self.heads, modulation) {
            affine(&mut hidden, &m.scale, &m.shift);
            let mut adapter = heads.down.run(&hidden)?;
            for (x, gate) in adapter.iter_mut().zip(&m.adapter_gate) {
                *x *= gate;
            }
            add(&mut hidden, &heads.up.run(&adapter)?);
        }
        let mut output = self.mixer.run(&hidden, state)?;
        if let Some(m) = modulation {
            for (x, gate) in output.iter_mut().zip(&m.output_gate) {
                *x *= gate;
            }
        }
        add(&mut output, &input);
        Ok(output)
    }
}

pub struct Model<'a> {
    #[cfg(any(windows, target_os = "linux"))]
    cuda: Option<std::rc::Rc<crate::cuda::Cuda>>,
    #[cfg(any(windows, target_os = "linux"))]
    device_parameters: [std::cell::OnceCell<std::rc::Rc<device::DeviceParameters>>; MAX_LOOPS],
    embedding: Matrix<'a>,
    lm_head: Matrix<'a>,
    norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    cond_first: Linear<'a>,
    cond_second: Linear<'a>,
    entry_norm: Vec<f32>,
    entry_gamma: Linear<'a>,
    entry_beta: Linear<'a>,
    input_mix: Linear<'a>,
    exit_gate: Linear<'a>,
    state_proj: Linear<'a>,
    state_alpha: Vec<f32>,
    conditioning: [OnceLock<SessionConditioning>; MAX_LOOPS],
}

struct LayerRun {
    state: MixerState,
    modulation: Option<Arc<Modulation>>,
}

struct Stage {
    layers: Vec<LayerRun>,
}

struct Entry {
    scale: Vec<f32>,
    shift: Vec<f32>,
    mix: Vec<f32>,
}

struct Recurrence {
    stage: Stage,
    entry: Option<Arc<Entry>>,
    exit_gate: Arc<[f32]>,
}

struct RecurrenceConditioning {
    layers: Vec<Option<Arc<Modulation>>>,
    entry: Option<Arc<Entry>>,
    exit_gate: Arc<[f32]>,
}

struct SessionConditioning {
    loops: Vec<RecurrenceConditioning>,
    output: Vec<Option<Arc<Modulation>>>,
}

pub struct Session {
    #[cfg(any(windows, target_os = "linux"))]
    device: Option<device::DeviceSession>,
    input: Stage,
    loops: Vec<Recurrence>,
    output: Stage,
}

pub(crate) struct Checkpoint {
    pub(crate) position: usize,
    recurrent: Vec<(Vec<f32>, Vec<f32>)>,
    #[cfg(any(windows, target_os = "linux"))]
    device: Option<device::DeviceCheckpoint>,
}

impl Session {
    pub(crate) fn checkpoint(&self, position: usize) -> Result<Checkpoint> {
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(device) = &self.device {
            return Ok(Checkpoint {
                position,
                recurrent: Vec::new(),
                device: Some(device.checkpoint()?),
            });
        }

        let recurrent = self
            .input
            .layers
            .iter()
            .chain(self.loops.iter().flat_map(|layer| &layer.stage.layers))
            .chain(&self.output.layers)
            .filter_map(|layer| match &layer.state {
                MixerState::Delta { conv, memory } => Some((conv.clone(), memory.clone())),
                _ => None,
            })
            .collect();
        Ok(Checkpoint {
            position,
            recurrent,
            #[cfg(any(windows, target_os = "linux"))]
            device: None,
        })
    }

    pub(crate) fn restore(&mut self, checkpoint: &Checkpoint) -> Result<()> {
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(device) = &mut self.device {
            return device.restore(
                checkpoint.position,
                checkpoint.device.as_ref().expect("CUDA checkpoint"),
            );
        }

        let mut recurrent = checkpoint.recurrent.iter();
        for layer in self
            .input
            .layers
            .iter_mut()
            .chain(
                self.loops
                    .iter_mut()
                    .flat_map(|layer| &mut layer.stage.layers),
            )
            .chain(&mut self.output.layers)
        {
            match &mut layer.state {
                MixerState::Attention { key, value } => {
                    key.truncate(checkpoint.position * KV_WIDTH);
                    value.truncate(checkpoint.position * KV_WIDTH);
                }
                MixerState::Delta { conv, memory } => {
                    let (saved_conv, saved_memory) =
                        recurrent.next().expect("recurrent checkpoint");
                    conv.clone_from(saved_conv);
                    memory.clone_from(saved_memory);
                }
                MixerState::Mlp => {}
            }
        }
        Ok(())
    }
}

impl<'a> Model<'a> {
    pub fn load(w: &Weights<'a>, config: Config) -> Result<Self> {
        ensure!(
            config.model_type == "dory2"
                && config.hidden_size == HIDDEN
                && config.vocab_size == VOCAB
                && (
                    config.n_input_layers,
                    config.n_recurrent_layers,
                    config.n_output_layers
                ) == (INPUT, RECURRENT, OUTPUT)
                && config.layer_types.len() == INPUT + RECURRENT + OUTPUT,
            "expected the NVIDIA Dory 2.0 4B BF16 checkpoint"
        );
        let layers = config
            .layer_types
            .iter()
            .enumerate()
            .map(|(i, kind)| {
                let name = format!("model.layers.{i}");
                Ok(Layer {
                    norm: w.vector(&format!("{name}.norm.weight"), &[HIDDEN])?,
                    mixer: Mixer::load(w, &format!("{name}.mixer"), kind)?,
                    heads: if i >= INPUT {
                        Some(Heads::load(w, &format!("{name}.loop_conditioning"))?)
                    } else {
                        None
                    },
                })
            })
            .collect::<Result<_>>()?;

        Ok(Self {
            #[cfg(any(windows, target_os = "linux"))]
            cuda: match &w.backend {
                crate::weights::Backend::Cuda(cuda) if cuda.resident() => Some(cuda.clone()),
                _ => None,
            },
            #[cfg(any(windows, target_os = "linux"))]
            device_parameters: std::array::from_fn(|_| std::cell::OnceCell::new()),
            embedding: w.matrix("model.embed_tokens.weight", VOCAB, HIDDEN)?,
            lm_head: w.matrix("lm_head.weight", VOCAB, HIDDEN)?,
            norm: w.vector("model.norm_f.weight", &[HIDDEN])?,
            layers,
            cond_first: w.linear("model.loop_conditioner.mlp.0", 2 * COND, COND, true)?,
            cond_second: w.linear("model.loop_conditioner.mlp.2", COND, COND, true)?,
            entry_norm: w.vector("model.loop_seam.entry_norm.weight", &[HIDDEN])?,
            entry_gamma: w.linear("model.loop_seam.entry_gamma", COND, HIDDEN, true)?,
            entry_beta: w.linear("model.loop_seam.entry_beta", COND, HIDDEN, true)?,
            input_mix: w.linear("model.loop_seam.input_mix", COND, HIDDEN, true)?,
            exit_gate: w.linear("model.loop_seam.exit_gate", COND, HIDDEN, true)?,
            state_proj: w.linear("model.state_update.proj", HIDDEN, HIDDEN, true)?,
            state_alpha: w
                .vector("model.state_update.base_alpha_raw", &[HIDDEN])?
                .into_iter()
                .map(softplus)
                .collect(),
            conditioning: std::array::from_fn(|_| OnceLock::new()),
        })
    }

    pub fn session(&self, loops: usize, prompt_len: usize) -> Result<Session> {
        ensure!(
            (1..=MAX_LOOPS).contains(&loops),
            "loops must be 1 through {MAX_LOOPS}"
        );
        let slot = &self.conditioning[loops - 1];
        let conditioning = if let Some(conditioning) = slot.get() {
            conditioning
        } else {
            let prepared = self.prepare_conditioning(loops)?;
            slot.get_or_init(|| prepared)
        };
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = prompt_len;
        let recurrent = &self.layers[INPUT..INPUT + RECURRENT];
        let mut session = Session {
            #[cfg(any(windows, target_os = "linux"))]
            device: None,
            input: Stage::new(&self.layers[..INPUT], &[]),
            loops: conditioning
                .loops
                .iter()
                .map(|conditioning| Recurrence {
                    stage: Stage::new(recurrent, &conditioning.layers),
                    entry: conditioning.entry.clone(),
                    exit_gate: Arc::clone(&conditioning.exit_gate),
                })
                .collect(),
            output: Stage::new(&self.layers[INPUT + RECURRENT..], &conditioning.output),
        };
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(cuda) = &self.cuda {
            let slot = &self.device_parameters[loops - 1];
            let parameters = if let Some(parameters) = slot.get() {
                parameters
            } else {
                let prepared =
                    std::rc::Rc::new(device::DeviceParameters::new(cuda, self, &session)?);
                slot.get_or_init(|| prepared)
            };
            session.device = Some(device::DeviceSession::new(
                cuda.clone(),
                std::rc::Rc::clone(parameters),
                prompt_len,
            )?);
        }
        Ok(session)
    }

    fn prepare_conditioning(&self, loops: usize) -> Result<SessionConditioning> {
        let budget = loops as f32 / MAX_LOOPS as f32;
        let prepare_stage = |layers: &[Layer<'_>], condition: &[f32]| {
            layers
                .iter()
                .map(|layer| {
                    layer
                        .heads
                        .as_ref()
                        .map(|head| -> Result<_> {
                            Ok(Arc::new(Modulation {
                                scale: plus_one(head.gamma.run(condition)?),
                                shift: head.beta.run(condition)?,
                                output_gate: plus_one(head.gate.run(condition)?),
                                adapter_gate: head.adapter_gate.run(condition)?,
                            }))
                        })
                        .transpose()
                })
                .collect::<Result<_>>()
        };

        let output_condition = self.condition(1.0, budget)?;
        let recurrent = &self.layers[INPUT..INPUT + RECURRENT];
        Ok(SessionConditioning {
            loops: (0..loops)
                .map(|i| {
                    let condition = self.condition((i + 1) as f32 / loops as f32, budget)?;
                    let mut exit_gate = self.exit_gate.run(&condition)?;
                    let entry = if i == 0 {
                        exit_gate = plus_one(exit_gate);
                        None
                    } else {
                        Some(Arc::new(Entry {
                            scale: plus_one(self.entry_gamma.run(&condition)?),
                            shift: self.entry_beta.run(&condition)?,
                            mix: self.input_mix.run(&condition)?,
                        }))
                    };
                    Ok(RecurrenceConditioning {
                        layers: prepare_stage(recurrent, &condition)?,
                        entry,
                        exit_gate: exit_gate.into(),
                    })
                })
                .collect::<Result<_>>()?,
            output: prepare_stage(&self.layers[INPUT + RECURRENT..], &output_condition)?,
        })
    }

    fn condition(&self, progress: f32, budget: f32) -> Result<Vec<f32>> {
        let mut embedding = Vec::with_capacity(2 * COND);
        for value in [progress, budget] {
            let half = COND / 2;
            let angles =
                (0..half).map(|i| 100.0 * value * (-100.0_f32.ln() * i as f32 / half as f32).exp());
            embedding.extend(angles.clone().map(f32::cos));
            embedding.extend(angles.map(f32::sin));
        }
        let mut hidden = self.cond_first.run(&embedding)?;
        for x in &mut hidden {
            *x = silu(*x);
        }
        self.cond_second.run(&hidden)
    }

    pub fn forward(&self, session: &mut Session, tokens: &[u32]) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "forward requires at least one token");
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(device) = &mut session.device {
            return device.logits(self, tokens);
        }
        let mut state = Vec::new();
        for &token in tokens {
            state = self.advance(session, token)?;
        }
        self.lm_head.run(&rms_norm(&state, &self.norm))
    }

    pub(crate) fn decode(&self, session: &mut Session, token: u32) -> Result<Vec<f32>> {
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(device) = &mut session.device {
            return device.decode(self, token);
        }
        self.forward(session, &[token])
    }

    fn advance(&self, session: &mut Session, token: u32) -> Result<Vec<f32>> {
        let embedding = self.embedding.row(token as usize);
        let input = session.input.run(&self.layers[..INPUT], embedding)?;
        let mut state = input.clone();
        for recurrence in &mut session.loops {
            let mut loop_input = state.clone();
            add(&mut loop_input, &input);
            let mut step = self.state_proj.run(&loop_input)?;
            for (step, alpha) in step.iter_mut().zip(&self.state_alpha) {
                *step = sigmoid(*step) * alpha;
            }
            let block_input = if let Some(entry) = &recurrence.entry {
                let mut hidden = rms_norm(&loop_input, &self.entry_norm);
                affine(&mut hidden, &entry.scale, &entry.shift);
                for ((x, skip), mix) in hidden.iter_mut().zip(&input).zip(&entry.mix) {
                    *x += skip * mix;
                }
                hidden
            } else {
                loop_input
            };
            let output = recurrence
                .stage
                .run(&self.layers[INPUT..INPUT + RECURRENT], block_input)?;
            for (((state, out), step), gate) in state
                .iter_mut()
                .zip(output)
                .zip(step)
                .zip(recurrence.exit_gate.iter())
            {
                let updated = *state + step * (out - *state);
                *state += gate * (updated - *state);
            }
        }

        session.output.run(&self.layers[INPUT + RECURRENT..], state)
    }
}

impl Stage {
    fn new(layers: &[Layer<'_>], modulation: &[Option<Arc<Modulation>>]) -> Self {
        debug_assert!(modulation.is_empty() || layers.len() == modulation.len());
        let layers = layers
            .iter()
            .enumerate()
            .map(|(i, layer)| LayerRun {
                state: layer.mixer.state(),
                modulation: modulation.get(i).cloned().flatten(),
            })
            .collect();
        Self { layers }
    }

    fn run(&mut self, layers: &[Layer<'_>], mut hidden: Vec<f32>) -> Result<Vec<f32>> {
        for (layer, run) in layers.iter().zip(&mut self.layers) {
            hidden = layer.run(hidden, &mut run.state, run.modulation.as_deref())?;
        }
        Ok(hidden)
    }
}

fn plus_one(mut values: Vec<f32>) -> Vec<f32> {
    for x in &mut values {
        *x += 1.0;
    }
    values
}

fn affine(values: &mut [f32], scale: &[f32], shift: &[f32]) {
    for ((x, s), b) in values.iter_mut().zip(scale).zip(shift) {
        *x = *x * s + b;
    }
}

fn add(values: &mut [f32], other: &[f32]) {
    for (x, y) in values.iter_mut().zip(other) {
        *x += y;
    }
}
