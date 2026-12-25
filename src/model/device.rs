use super::{HIDDEN, INPUT, Layer, Model, RECURRENT, Session, Stage, VOCAB};
use crate::{
    cuda::{Buffer, Cuda, DevicePtr, cuda_kernel},
    mixers::{KV_WIDTH as KV, Mixer},
    weights::Linear,
};
use anyhow::Result;
use std::rc::Rc;

const CHUNK: usize = 64;
const CHANNELS: usize = 11264;
const HISTORY: usize = CHANNELS * 3;
const DELTA_STATE: usize = 96 * 64 * 32;

fn offset(ptr: DevicePtr, floats: usize) -> DevicePtr {
    ptr + (floats as u64) * 4
}

fn grid(elements: usize) -> (u32, u32) {
    ((elements as u32).div_ceil(128), 1)
}

struct Cache {
    key: Buffer,
    value: Buffer,
    capacity: usize,
}

impl Cache {
    fn new(cuda: &Cuda, capacity: usize) -> Result<Self> {
        Ok(Self {
            key: cuda.allocate(capacity * KV * 4)?,
            value: cuda.allocate(capacity * KV * 4)?,
            capacity,
        })
    }

    fn reserve(&mut self, cuda: &Cuda, past: usize, needed: usize) -> Result<()> {
        if needed > self.capacity {
            let larger = Self::new(cuda, needed.next_power_of_two())?;
            if past > 0 {
                cuda.copy(larger.key.ptr(), self.key.ptr(), past * KV)?;
                cuda.copy(larger.value.ptr(), self.value.ptr(), past * KV)?;
            }
            *self = larger;
        }
        Ok(())
    }
}

enum MixerPlan {
    Mlp,
    Attention(Cache),
    Delta {
        history: Buffer,
        state: Buffer,
        parameters: Buffer,
    },
}

struct DeviceLayer {
    norm: Buffer,
    modulation: Option<Buffer>,
    mixer: MixerPlan,
}

struct DeviceLoop {
    stage: Vec<DeviceLayer>,
    entry: Option<Buffer>,
    gate: Buffer,
}

pub(super) struct DeviceSession {
    cuda: Rc<Cuda>,
    work: Workspace,
    input: Vec<DeviceLayer>,
    loops: Vec<DeviceLoop>,
    output: Vec<DeviceLayer>,
    entry_norm: Buffer,
    final_norm: Buffer,
    alpha: Buffer,
    state_bias: Buffer,
    past: usize,
}

pub(super) struct DeviceCheckpoint(Buffer);

struct Workspace {
    input: Buffer,
    state: Buffer,
    loop_input: Buffer,
    block: Buffer,
    steps: Buffer,
    normalized: Buffer,
    rank: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    z: Buffer,
    a: Buffer,
    b: Buffer,
    mixed: Buffer,
    output: Buffer,
    hi: Buffer,
    lo: Buffer,
    logits: Buffer,
}

impl Workspace {
    fn new(cuda: &Cuda) -> Result<Self> {
        let batch = |width| cuda.allocate(CHUNK * width * 4);
        Ok(Self {
            input: batch(HIDDEN)?,
            state: batch(HIDDEN)?,
            loop_input: batch(HIDDEN)?,
            block: batch(HIDDEN)?,
            steps: batch(HIDDEN)?,
            normalized: batch(HIDDEN)?,
            rank: batch(256)?,
            q: batch(HIDDEN)?,
            k: batch(1536)?,
            v: batch(9216)?,
            z: batch(HIDDEN)?,
            a: batch(96)?,
            b: batch(288)?,
            mixed: batch(12288)?,
            output: batch(HIDDEN)?,
            hi: cuda.allocate(CHUNK * 12288 * 2)?,
            lo: cuda.allocate(CHUNK * 12288 * 2)?,
            logits: cuda.allocate(VOCAB * 4)?,
        })
    }

    fn project(
        &self,
        cuda: &Cuda,
        input: DevicePtr,
        width: usize,
        count: usize,
        projections: &[(&Linear<'_>, DevicePtr)],
    ) -> Result<()> {
        if count == 1 {
            for &(linear, output) in projections {
                linear.matrix.device()?.launch(input, output)?;
            }
        } else {
            let elements = count * width;
            let padded = count.next_multiple_of(16) * width;
            cuda_kernel!(cuda, "pack", grid(padded), 128;
                input, self.hi.ptr(), self.lo.ptr(), elements as u32, padded as u32)?;
            for &(linear, output) in projections {
                linear
                    .matrix
                    .device()?
                    .batched(self.hi.ptr(), self.lo.ptr(), output, count)?;
            }
        }
        Ok(())
    }
}

fn upload_stage(cuda: &Cuda, layers: &[Layer<'_>], stage: &Stage) -> Result<Vec<DeviceLayer>> {
    layers
        .iter()
        .zip(&stage.layers)
        .map(|(layer, run)| {
            let modulation = run
                .modulation
                .as_ref()
                .map(|m| {
                    cuda.floats(&[&m.scale[..], &m.shift, &m.output_gate, &m.adapter_gate].concat())
                })
                .transpose()?;
            let mixer = match &layer.mixer {
                Mixer::Mlp { .. } => MixerPlan::Mlp,
                Mixer::Attention(_) => MixerPlan::Attention(Cache::new(cuda, CHUNK)?),
                Mixer::Delta(m) => MixerPlan::Delta {
                    history: cuda.zero_floats(HISTORY)?,
                    state: cuda.zero_floats(DELTA_STATE)?,
                    parameters: cuda
                        .floats(&[&m.conv[..], &m.norm, &m.decay_scale, &m.decay_bias].concat())?,
                },
            };
            Ok(DeviceLayer {
                norm: cuda.floats(&layer.norm)?,
                modulation,
                mixer,
            })
        })
        .collect()
}

impl DeviceSession {
    fn recurrent_buffers(&self) -> impl Iterator<Item = (DevicePtr, usize)> + '_ {
        self.input
            .iter()
            .chain(self.loops.iter().flat_map(|layer| &layer.stage))
            .chain(&self.output)
            .filter_map(|layer| match &layer.mixer {
                MixerPlan::Delta { history, state, .. } => {
                    Some([(history.ptr(), HISTORY), (state.ptr(), DELTA_STATE)])
                }
                _ => None,
            })
            .flatten()
    }

    pub(super) fn checkpoint(&self) -> Result<DeviceCheckpoint> {
        let elements = self
            .recurrent_buffers()
            .map(|(_, count)| count)
            .sum::<usize>();
        let data = self.cuda.allocate(elements * size_of::<f32>())?;
        let mut cursor = data.ptr();
        for (source, count) in self.recurrent_buffers() {
            self.cuda.copy(cursor, source, count)?;
            cursor = offset(cursor, count);
        }
        Ok(DeviceCheckpoint(data))
    }

    pub(super) fn restore(&mut self, position: usize, checkpoint: DeviceCheckpoint) -> Result<()> {
        let mut cursor = checkpoint.0.ptr();
        for (destination, count) in self.recurrent_buffers() {
            self.cuda.copy(destination, cursor, count)?;
            cursor = offset(cursor, count);
        }
        // The attention buffers retain the prefix in place. Future tokens overwrite its suffix.
        self.past = position;
        Ok(())
    }

    pub(super) fn new(cuda: Rc<Cuda>, model: &Model<'_>, session: &Session) -> Result<Self> {
        let input = upload_stage(&cuda, &model.layers[..INPUT], &session.input)?;
        let layers = &model.layers[INPUT..INPUT + RECURRENT];
        let loops = session
            .loops
            .iter()
            .map(|r| {
                let entry = r
                    .entry
                    .as_ref()
                    .map(|e| cuda.floats(&[&e.scale[..], &e.shift, &e.mix].concat()))
                    .transpose()?;
                Ok(DeviceLoop {
                    stage: upload_stage(&cuda, layers, &r.stage)?,
                    entry,
                    gate: cuda.floats(&r.exit_gate)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            work: Workspace::new(&cuda)?,
            input,
            loops,
            output: upload_stage(&cuda, &model.layers[INPUT + RECURRENT..], &session.output)?,
            entry_norm: cuda.floats(&model.entry_norm)?,
            final_norm: cuda.floats(&model.norm)?,
            alpha: cuda.floats(&model.state_alpha)?,
            state_bias: cuda.floats(&model.state_proj.bias)?,
            past: 0,
            cuda,
        })
    }

    pub(super) fn logits(&mut self, model: &Model<'_>, tokens: &[u32]) -> Result<Vec<f32>> {
        let cuda = &self.cuda;
        let w = &self.work;
        for chunk in tokens.chunks(CHUNK) {
            let count = chunk.len();
            let n = count * HIDDEN;
            let mut embed = Vec::with_capacity(n);
            for &token in chunk {
                embed.extend(model.embedding.row(token as usize));
            }
            w.input.upload(&embed)?;
            run_stage(
                cuda,
                w,
                &model.layers[..INPUT],
                &mut self.input,
                w.input.ptr(),
                count,
                self.past,
            )?;
            w_copy(cuda, &w.state, &w.input, n)?;
            for r in &mut self.loops {
                w_copy(cuda, &w.loop_input, &w.state, n)?;
                cuda_kernel!(cuda, "add", grid(n), 128; w.loop_input.ptr(), w.input.ptr(), 0u64, HIDDEN as u32, n as u32)?;
                w.project(
                    cuda,
                    w.loop_input.ptr(),
                    HIDDEN,
                    count,
                    &[(&model.state_proj, w.steps.ptr())],
                )?;
                if let Some(entry) = &r.entry {
                    cuda_kernel!(cuda, "rms", (count as u32, 1), 128;
                        w.loop_input.ptr(), w.block.ptr(), self.entry_norm.ptr(), entry.ptr(),
                        offset(entry.ptr(), HIDDEN), w.input.ptr(), offset(entry.ptr(), 2 * HIDDEN), HIDDEN as u32, 1u32)?;
                } else {
                    w_copy(cuda, &w.block, &w.loop_input, n)?;
                }
                run_stage(
                    cuda,
                    w,
                    &model.layers[INPUT..INPUT + RECURRENT],
                    &mut r.stage,
                    w.block.ptr(),
                    count,
                    self.past,
                )?;
                cuda_kernel!(cuda, "blend", grid(n), 128; w.state.ptr(), w.block.ptr(), w.steps.ptr(), self.state_bias.ptr(), self.alpha.ptr(), r.gate.ptr(), n as u32)?;
            }
            run_stage(
                cuda,
                w,
                &model.layers[INPUT + RECURRENT..],
                &mut self.output,
                w.state.ptr(),
                count,
                self.past,
            )?;
            self.past += count;
        }
        let last = offset(w.state.ptr(), ((tokens.len() - 1) % CHUNK) * HIDDEN);
        cuda_kernel!(cuda, "rms", (1, 1), 128; last, w.normalized.ptr(), self.final_norm.ptr(),
            0u64, 0u64, 0u64, 0u64, HIDDEN as u32, 1u32)?;
        model
            .lm_head
            .device()?
            .launch(w.normalized.ptr(), w.logits.ptr())?;
        cuda.download(w.logits.ptr(), VOCAB)
    }
}

fn w_copy(cuda: &Cuda, dest: &Buffer, source: &Buffer, count: usize) -> Result<()> {
    cuda.copy(dest.ptr(), source.ptr(), count)
}

fn run_stage(
    cuda: &Cuda,
    w: &Workspace,
    layers: &[Layer<'_>],
    plan: &mut [DeviceLayer],
    residual: DevicePtr,
    count: usize,
    past: usize,
) -> Result<()> {
    let h = HIDDEN as u32;
    let n = count * HIDDEN;
    let norm = w.normalized.ptr();
    let output = w.output.ptr();
    for (layer, p) in layers.iter().zip(plan) {
        let (scale, shift, gate, adapter_gate) = p.modulation.as_ref().map_or((0, 0, 0, 0), |m| {
            let ptr = m.ptr();
            (
                ptr,
                offset(ptr, HIDDEN),
                offset(ptr, HIDDEN * 2),
                offset(ptr, HIDDEN * 3),
            )
        });
        cuda_kernel!(cuda, "rms", (count as u32, 1), 128;
            residual, norm, p.norm.ptr(), scale, shift, 0u64, 0u64, h, 1u32)?;
        if let Some(heads) = &layer.heads {
            let rank = w.rank.ptr();
            w.project(cuda, norm, HIDDEN, count, &[(&heads.down, rank)])?;
            cuda_kernel!(cuda, "activate", grid(count*256), 128; rank, adapter_gate, 256u32, (count*256) as u32)?;
            w.project(cuda, rank, 256, count, &[(&heads.up, output)])?;
            cuda_kernel!(cuda, "add", grid(n), 128; norm, output, 0u64, h, n as u32)?;
        }
        match (&layer.mixer, &mut p.mixer) {
            (Mixer::Mlp { up, down }, MixerPlan::Mlp) => {
                let mixed = w.mixed.ptr();
                w.project(cuda, norm, HIDDEN, count, &[(up, mixed)])?;
                cuda_kernel!(cuda, "activate", grid(count*12288), 128; mixed, 0u64, 12288u32, (count*12288) as u32)?;
                w.project(cuda, mixed, 12288, count, &[(down, output)])?;
            }
            (Mixer::Attention(m), MixerPlan::Attention(cache)) => {
                let count_written = if count == 1 {
                    1
                } else {
                    count.next_multiple_of(16)
                };
                cache.reserve(cuda, past, past + count_written)?;
                let key = cache.key.ptr();
                let value = cache.value.ptr();
                w.project(
                    cuda,
                    norm,
                    HIDDEN,
                    count,
                    &[
                        (&m.q, w.q.ptr()),
                        (&m.k, offset(key, past * KV)),
                        (&m.v, offset(value, past * KV)),
                    ],
                )?;
                cuda_kernel!(cuda, "attention", (24, count as u32), 32;
                    w.q.ptr(), key, value, w.mixed.ptr(), past as u32)?;
                w.project(cuda, w.mixed.ptr(), HIDDEN, count, &[(&m.out, output)])?;
            }
            (
                Mixer::Delta(m),
                MixerPlan::Delta {
                    history,
                    state,
                    parameters,
                },
            ) => {
                let (v, k, q, z, a, b) = (
                    w.v.ptr(),
                    w.k.ptr(),
                    w.q.ptr(),
                    w.z.ptr(),
                    w.a.ptr(),
                    w.b.ptr(),
                );
                w.project(
                    cuda,
                    norm,
                    HIDDEN,
                    count,
                    &[
                        (&m.v, v),
                        (&m.k, k),
                        (&m.q, q),
                        (&m.z, z),
                        (&m.a, a),
                        (&m.b, b),
                    ],
                )?;
                let p = parameters.ptr();
                cuda_kernel!(cuda, "convolve", grid(CHANNELS), 128; v,k,q,history.ptr(),p,count as u32)?;
                cuda_kernel!(cuda, "l2", ((count*24) as u32,1),32; k)?;
                cuda_kernel!(cuda, "l2", ((count*8) as u32,1),32; q)?;
                let weights = offset(p, CHANNELS * 4);
                let scale = offset(weights, HIDDEN);
                let bias = offset(scale, 96);
                cuda_kernel!(cuda, "delta", (96,1),32; v,k,q,a,b,z,scale,bias,state.ptr(),w.mixed.ptr(),count as u32)?;
                cuda_kernel!(cuda, "rms", ((count*8) as u32,1),128; w.mixed.ptr(),norm,weights,0u64,0u64,0u64,0u64,384u32,8u32)?;
                w.project(cuda, norm, HIDDEN, count, &[(&m.out, output)])?;
            }
            _ => unreachable!("device state was created from this layer"),
        }
        cuda_kernel!(cuda, "add", grid(n), 128; residual, output, gate, h, n as u32)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{Backend, Index, Weights};
    use safetensors::SafeTensors;
    use std::{fs, path::Path};

    #[test]
    #[ignore = "requires the NVIDIA driver and Dory BF16 weights in weights/"]
    fn batched_prefill_preserves_logits_and_decode_state() -> Result<()> {
        let folder = Path::new("weights");
        let index: Index =
            serde_json::from_slice(&fs::read(folder.join("model.safetensors.index.json"))?)?;
        let files = index.files(folder)?;
        let config = fs::read(folder.join("config.json"))?;
        let shards = || {
            files
                .iter()
                .map(|(name, map)| Ok((name.as_str(), SafeTensors::deserialize(map)?)))
                .collect::<Result<_>>()
        };
        let gpu = Model::load(
            &Weights {
                index,
                shards: shards()?,
                backend: Backend::init("cuda")?,
            },
            serde_json::from_slice(&config)?,
        )?;
        assert!(gpu.cuda.is_some(), "test requires device-resident kernels");

        let cpu = Model::load(
            &Weights {
                index: serde_json::from_slice(&fs::read(
                    folder.join("model.safetensors.index.json"),
                )?)?,
                shards: shards()?,
                backend: Backend::Cpu,
            },
            serde_json::from_slice(&config)?,
        )?;
        let short = [10, 2089, 284, 55, 19, 600];
        assert_close(
            &cpu.forward(&mut cpu.session(2)?, &short)?,
            &gpu.forward(&mut gpu.session(2)?, &short)?,
        );

        let prefix: Vec<_> = (0..CHUNK + 5).map(|i| short[i % short.len()]).collect();
        let mut batch = gpu.session(2)?;
        let mut incremental = gpu.session(2)?;
        let batched_logits = gpu.forward(&mut batch, &prefix)?;
        let mut logits = Vec::new();
        for token in &prefix {
            logits = gpu.forward(&mut incremental, &[*token])?;
        }
        assert_close(&batched_logits, &logits);
        let checkpoint = batch.checkpoint(prefix.len())?;
        for token in [901, 205, 73] {
            assert_close(
                &gpu.forward(&mut batch, &[token])?,
                &gpu.forward(&mut incremental, &[token])?,
            );
        }
        batch.restore(checkpoint)?;
        let continuation = [55, 900, 550];
        let mut branched = gpu.session(2)?;
        gpu.forward(&mut branched, &prefix)?;
        assert_close(
            &gpu.forward(&mut branched, &continuation)?,
            &gpu.forward(&mut batch, &continuation)?,
        );
        Ok(())
    }

    fn assert_close(reference: &[f32], actual: &[f32]) {
        assert_eq!(reference.len(), actual.len());
        let max_diff = reference
            .iter()
            .zip(actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(actual.iter().all(|x| x.is_finite()));
        assert!(max_diff < 0.015, "max logit difference {max_diff}");
        let best = |logits: &[f32]| {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        assert_eq!(best(reference), best(actual));
    }
}
