use super::{HIDDEN, INPUT, Layer, Model, RECURRENT, Session, Stage, VOCAB};
use crate::{
    cuda::{Buffer, Cuda, DevicePtr, GraphExec, cuda_kernel},
    mixers::{KV_WIDTH as KV, Mixer},
    weights::Linear,
};
use anyhow::Result;
use std::rc::Rc;

const ATTENTION_INITIAL_CAPACITY: usize = 64;
const PREFILL_CHUNK: usize = 256;
const BLAS_PREFILL_CHUNK: usize = 544;
const CHANNELS: usize = 11264;
const HISTORY: usize = CHANNELS * 3;
const DELTA_STATE: usize = 96 * 64 * 32;

fn offset(ptr: DevicePtr, floats: usize) -> DevicePtr {
    ptr + (floats as u64) * 4
}

fn grid(elements: usize) -> (u32, u32) {
    ((elements as u32).div_ceil(128), 1)
}

fn prefill_slots(tokens: usize, chunk_size: usize) -> usize {
    // A single-token tail uses matvec and has no padding.
    if tokens % chunk_size == 1 {
        tokens
    } else {
        tokens.next_multiple_of(16)
    }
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
    Delta { history: Buffer, state: Buffer },
}

enum MixerParameters {
    Mlp,
    Attention,
    Delta(Buffer),
}

struct LayerParameters {
    norm: Buffer,
    modulation: Option<Buffer>,
    mixer: MixerParameters,
}

struct DeviceLayer {
    parameters: Rc<LayerParameters>,
    mixer: MixerPlan,
}

struct LoopParameters {
    stage: Vec<Rc<LayerParameters>>,
    entry: Option<Buffer>,
    gate: Buffer,
}

pub(super) struct DeviceParameters {
    input: Vec<Rc<LayerParameters>>,
    loops: Vec<LoopParameters>,
    output: Vec<Rc<LayerParameters>>,
    entry_norm: Buffer,
    final_norm: Buffer,
    alpha: Buffer,
    state_bias: Buffer,
}

pub(super) struct DeviceSession {
    // Drop the graph before any of the buffers it references.
    graph: Option<GraphExec>,
    graphs_enabled: bool,
    cuda: Rc<Cuda>,
    parameters: Rc<DeviceParameters>,
    work: Workspace,
    input: Vec<DeviceLayer>,
    loops: Vec<Vec<DeviceLayer>>,
    output: Vec<DeviceLayer>,
    attention_capacity: usize,
    past: usize,
    chunk_size: usize,
}

pub(super) struct DeviceCheckpoint(Buffer);

#[derive(Clone, Copy)]
struct Chunk {
    count: usize,
    past: usize,
    decode_position: DevicePtr,
}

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
    packed: Buffer,
    joined: Option<Buffer>,
    logits: Buffer,
    decode_position: Buffer,
}

impl Workspace {
    fn new(cuda: &Cuda, chunk_size: usize) -> Result<Self> {
        let batch = |width| cuda.allocate(chunk_size * width * 4);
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
            packed: batch(12288)?,
            joined: cuda.blas_prefill().then(|| batch(2 * 12288)).transpose()?,
            logits: cuda.allocate(VOCAB * 4)?,
            decode_position: cuda.allocate(size_of::<u32>())?,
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
                linear.matrix.device()?.launch_decode(input, output)?;
            }
        } else {
            let (hi, lo) = self.pack(cuda, input, width, count)?;
            for &(linear, output) in projections {
                linear.matrix.device()?.batched(
                    hi,
                    lo,
                    output,
                    count,
                    self.joined.as_ref().map(Buffer::ptr),
                )?;
            }
        }
        Ok(())
    }

    fn pack(
        &self,
        cuda: &Cuda,
        input: DevicePtr,
        width: usize,
        count: usize,
    ) -> Result<(DevicePtr, DevicePtr)> {
        let elements = count * width;
        let padded = count.next_multiple_of(16) * width;
        let hi = self.packed.ptr();
        let lo = hi + (padded as u64) * 2;
        cuda_kernel!(cuda, "pack", grid(padded), 128;
            input, hi, lo, elements as u32, padded as u32)?;
        Ok((hi, lo))
    }

    fn mlp(
        &self,
        cuda: &Cuda,
        up: &Linear<'_>,
        down: &Linear<'_>,
        input: DevicePtr,
        output: DevicePtr,
        count: usize,
    ) -> Result<()> {
        const WIDTH: usize = 12288;
        let joined = self
            .joined
            .as_ref()
            .filter(|_| count >= 16)
            .map(Buffer::ptr);
        let custom = cuda.n1x_mlp(count);
        if custom || joined.is_some() {
            let (hi, lo) = self.pack(cuda, input, HIDDEN, count)?;
            let padded = count.next_multiple_of(16);
            if custom {
                let packed = self.mixed.ptr();
                up.matrix
                    .device()?
                    .n1x_mlp_pack(hi, lo, packed, padded as u32)?;
                let minor = packed + (padded * WIDTH * 2) as u64;
                return down
                    .matrix
                    .device()?
                    .batched(packed, minor, output, count, joined);
            }
            if let Some(scratch) = joined
                && let Some(product_lo) =
                    up.matrix
                        .device()?
                        .joined_product(hi, scratch, padded as u32)?
            {
                let quads = count * WIDTH / 4;
                let padded_quads = padded * WIDTH / 4;
                let lo = hi + (padded * WIDTH * 2) as u64;
                cuda_kernel!(cuda, "merge_relu_squared_pack", grid(padded_quads), 128;
                    scratch, product_lo, hi, lo, quads as u32, padded_quads as u32)?;
                return down
                    .matrix
                    .device()?
                    .batched(hi, lo, output, count, Some(scratch));
            }
        }

        let mixed = self.mixed.ptr();
        self.project(cuda, input, HIDDEN, count, &[(up, mixed)])?;
        cuda_kernel!(cuda, "activate", grid(count * WIDTH), 128;
            mixed, 0u64, WIDTH as u32, (count * WIDTH) as u32)?;
        self.project(cuda, mixed, WIDTH, count, &[(down, output)])
    }
}

fn upload_stage(
    cuda: &Cuda,
    layers: &[Layer<'_>],
    stage: &Stage,
) -> Result<Vec<Rc<LayerParameters>>> {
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
                Mixer::Mlp { .. } => MixerParameters::Mlp,
                Mixer::Attention(_) => MixerParameters::Attention,
                Mixer::Delta(m) => MixerParameters::Delta(
                    cuda.floats(&[&m.conv[..], &m.norm, &m.decay_scale, &m.decay_bias].concat())?,
                ),
            };
            Ok(Rc::new(LayerParameters {
                norm: cuda.floats(&layer.norm)?,
                modulation,
                mixer,
            }))
        })
        .collect()
}

fn fresh_stage(
    cuda: &Cuda,
    stage: &[Rc<LayerParameters>],
    attention_capacity: usize,
) -> Result<Vec<DeviceLayer>> {
    stage
        .iter()
        .map(|parameters| {
            let mixer = match &parameters.mixer {
                MixerParameters::Mlp => MixerPlan::Mlp,
                MixerParameters::Attention => {
                    MixerPlan::Attention(Cache::new(cuda, attention_capacity)?)
                }
                MixerParameters::Delta(_) => MixerPlan::Delta {
                    history: cuda.zero_floats(HISTORY)?,
                    state: cuda.zero_floats(DELTA_STATE)?,
                },
            };
            Ok(DeviceLayer {
                parameters: Rc::clone(parameters),
                mixer,
            })
        })
        .collect()
}

impl DeviceParameters {
    pub(super) fn new(cuda: &Cuda, model: &Model<'_>, session: &Session) -> Result<Self> {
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
                Ok(LoopParameters {
                    stage: upload_stage(cuda, layers, &r.stage)?,
                    entry,
                    gate: cuda.floats(&r.exit_gate)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            input: upload_stage(cuda, &model.layers[..INPUT], &session.input)?,
            loops,
            output: upload_stage(cuda, &model.layers[INPUT + RECURRENT..], &session.output)?,
            entry_norm: cuda.floats(&model.entry_norm)?,
            final_norm: cuda.floats(&model.norm)?,
            alpha: cuda.floats(&model.state_alpha)?,
            state_bias: cuda.floats(&model.state_proj.bias)?,
        })
    }
}

impl DeviceSession {
    fn recurrent_buffers(&self) -> impl Iterator<Item = (DevicePtr, usize)> + '_ {
        self.input
            .iter()
            .chain(self.loops.iter().flatten())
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

    pub(super) fn restore(&mut self, position: usize, checkpoint: &DeviceCheckpoint) -> Result<()> {
        let mut cursor = checkpoint.0.ptr();
        for (destination, count) in self.recurrent_buffers() {
            self.cuda.copy(destination, cursor, count)?;
            cursor = offset(cursor, count);
        }
        // The attention buffers retain the prefix in place. Future tokens overwrite its suffix.
        self.past = position;
        Ok(())
    }

    pub(super) fn new(
        cuda: Rc<Cuda>,
        parameters: Rc<DeviceParameters>,
        prompt_len: usize,
    ) -> Result<Self> {
        let chunk_size = if cuda.blas_prefill() {
            BLAS_PREFILL_CHUNK
        } else {
            PREFILL_CHUNK
        };
        let attention_capacity = prefill_slots(prompt_len, chunk_size)
            .max(ATTENTION_INITIAL_CAPACITY)
            .next_power_of_two();
        let loops = parameters
            .loops
            .iter()
            .map(|r| fresh_stage(&cuda, &r.stage, attention_capacity))
            .collect::<Result<_>>()?;
        Ok(Self {
            graph: None,
            graphs_enabled: cuda.graphs_enabled(),
            work: Workspace::new(&cuda, chunk_size)?,
            input: fresh_stage(&cuda, &parameters.input, attention_capacity)?,
            loops,
            output: fresh_stage(&cuda, &parameters.output, attention_capacity)?,
            parameters,
            attention_capacity,
            past: 0,
            chunk_size,
            cuda,
        })
    }

    pub(super) fn logits(&mut self, model: &Model<'_>, tokens: &[u32]) -> Result<Vec<f32>> {
        // Every full chunk ends on a tile boundary. Reserve once for a padded
        // final chunk, avoiding repeated copies of the prefix during prefill.
        self.reserve_attention(prefill_slots(tokens.len(), self.chunk_size))?;
        for chunk in tokens.chunks(self.chunk_size) {
            let count = chunk.len();
            let mut embed = Vec::with_capacity(count * HIDDEN);
            for &token in chunk {
                embed.extend(model.embedding.row(token as usize));
            }
            self.work.input.upload(&embed)?;
            self.run_chunk(model, count, 0)?;
            self.past += count;
        }
        self.project_logits(model, (tokens.len() - 1) % self.chunk_size)?;
        self.cuda.download(self.work.logits.ptr(), VOCAB)
    }

    pub(super) fn decode(&mut self, model: &Model<'_>, token: u32) -> Result<Vec<f32>> {
        if !self.graphs_enabled {
            return self.logits(model, &[token]);
        }

        self.reserve_attention(1)?;
        self.work
            .input
            .upload(&model.embedding.row(token as usize))?;
        self.work.decode_position.upload(&[self.past as u32])?;
        if self.graph.is_none() {
            let cuda = Rc::clone(&self.cuda);
            match cuda.capture_graph(|| {
                self.run_chunk(model, 1, self.work.decode_position.ptr())?;
                self.project_logits(model, 0)
            }) {
                Ok(graph) => self.graph = Some(graph),
                Err(error) => {
                    // Capture queues graph nodes without executing them. Eager execution
                    // can start from the same session if capture or instantiation fails.
                    eprintln!("CUDA Graph capture unavailable: {error:#}");
                    self.graphs_enabled = false;
                    return self.logits(model, &[token]);
                }
            }
        }

        self.graph
            .as_ref()
            .expect("decode graph captured")
            .launch()?;
        self.past += 1;
        self.cuda.download(self.work.logits.ptr(), VOCAB)
    }

    fn reserve_attention(&mut self, written: usize) -> Result<()> {
        let needed = self.past + written;
        if needed <= self.attention_capacity {
            return Ok(());
        }
        self.graph = None;
        for layer in self
            .input
            .iter_mut()
            .chain(self.loops.iter_mut().flatten())
            .chain(&mut self.output)
        {
            if let MixerPlan::Attention(cache) = &mut layer.mixer {
                cache.reserve(&self.cuda, self.past, needed)?;
            }
        }
        self.attention_capacity = needed.next_power_of_two();
        Ok(())
    }

    fn run_chunk(
        &mut self,
        model: &Model<'_>,
        count: usize,
        decode_position: DevicePtr,
    ) -> Result<()> {
        let cuda = &self.cuda;
        let w = &self.work;
        let n = count * HIDDEN;
        let chunk = Chunk {
            count,
            past: self.past,
            decode_position,
        };
        run_stage(
            cuda,
            w,
            &model.layers[..INPUT],
            &mut self.input,
            w.input.ptr(),
            chunk,
        )?;
        w_copy(cuda, &w.state, &w.input, n)?;
        for (r, parameters) in self.loops.iter_mut().zip(&self.parameters.loops) {
            w_copy(cuda, &w.loop_input, &w.state, n)?;
            cuda_kernel!(cuda, "add", grid(n), 128; w.loop_input.ptr(), w.input.ptr(), 0u64, HIDDEN as u32, n as u32)?;
            w.project(
                cuda,
                w.loop_input.ptr(),
                HIDDEN,
                count,
                &[(&model.state_proj, w.steps.ptr())],
            )?;
            if let Some(entry) = &parameters.entry {
                cuda_kernel!(cuda, "rms", (count as u32, 1), 128;
                        w.loop_input.ptr(), w.block.ptr(), self.parameters.entry_norm.ptr(), entry.ptr(),
                        offset(entry.ptr(), HIDDEN), w.input.ptr(), offset(entry.ptr(), 2 * HIDDEN), HIDDEN as u32, 1u32)?;
            } else {
                w_copy(cuda, &w.block, &w.loop_input, n)?;
            }
            run_stage(
                cuda,
                w,
                &model.layers[INPUT..INPUT + RECURRENT],
                r,
                w.block.ptr(),
                chunk,
            )?;
            cuda_kernel!(cuda, "blend", grid(n), 128; w.state.ptr(), w.block.ptr(), w.steps.ptr(), self.parameters.state_bias.ptr(), self.parameters.alpha.ptr(), parameters.gate.ptr(), n as u32)?;
        }
        run_stage(
            cuda,
            w,
            &model.layers[INPUT + RECURRENT..],
            &mut self.output,
            w.state.ptr(),
            chunk,
        )?;
        Ok(())
    }

    fn project_logits(&self, model: &Model<'_>, row: usize) -> Result<()> {
        let cuda = &self.cuda;
        let w = &self.work;
        let last = offset(w.state.ptr(), row * HIDDEN);
        cuda_kernel!(cuda, "rms", (1, 1), 128; last, w.normalized.ptr(), self.parameters.final_norm.ptr(),
            0u64, 0u64, 0u64, 0u64, HIDDEN as u32, 1u32)?;
        model
            .lm_head
            .device()?
            .launch_decode(w.normalized.ptr(), w.logits.ptr())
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
    chunk: Chunk,
) -> Result<()> {
    let Chunk {
        count,
        past,
        decode_position,
    } = chunk;
    let h = HIDDEN as u32;
    let n = count * HIDDEN;
    let norm = w.normalized.ptr();
    let output = w.output.ptr();
    for (layer, p) in layers.iter().zip(plan) {
        let parameters = &p.parameters;
        let (scale, shift, gate, adapter_gate) =
            parameters.modulation.as_ref().map_or((0, 0, 0, 0), |m| {
                let ptr = m.ptr();
                (
                    ptr,
                    offset(ptr, HIDDEN),
                    offset(ptr, HIDDEN * 2),
                    offset(ptr, HIDDEN * 3),
                )
            });
        cuda_kernel!(cuda, "rms", (count as u32, 1), 128;
            residual, norm, parameters.norm.ptr(), scale, shift, 0u64, 0u64, h, 1u32)?;
        if let Some(heads) = &layer.heads {
            let rank = w.rank.ptr();
            w.project(cuda, norm, HIDDEN, count, &[(&heads.down, rank)])?;
            cuda_kernel!(cuda, "activate", grid(count*256), 128; rank, adapter_gate, 256u32, (count*256) as u32)?;
            w.project(cuda, rank, 256, count, &[(&heads.up, output)])?;
            cuda_kernel!(cuda, "add", grid(n), 128; norm, output, 0u64, h, n as u32)?;
        }
        match (&layer.mixer, &mut p.mixer) {
            (Mixer::Mlp { up, down }, MixerPlan::Mlp) => {
                w.mlp(cuda, up, down, norm, output, count)?;
            }
            (Mixer::Attention(m), MixerPlan::Attention(cache)) => {
                let key = cache.key.ptr();
                let value = cache.value.ptr();
                let (key_dst, value_dst) = if decode_position == 0 {
                    (offset(key, past * KV), offset(value, past * KV))
                } else {
                    (w.k.ptr(), w.v.ptr())
                };
                w.project(
                    cuda,
                    norm,
                    HIDDEN,
                    count,
                    &[(&m.q, w.q.ptr()), (&m.k, key_dst), (&m.v, value_dst)],
                )?;
                if decode_position != 0 {
                    cuda_kernel!(cuda, "append_kv", grid(KV), 128;
                        key, value, key_dst, value_dst, decode_position)?;
                }
                if count >= 64 {
                    cuda_kernel!(cuda, "attention_prefill_tile", (8, (count * 3).div_ceil(8) as u32), 256;
                        w.q.ptr(), key, value, w.mixed.ptr(), past as u32, count as u32)?;
                } else if count == 1 || count >= 16 {
                    cuda_kernel!(cuda, "attention_split", (24, count as u32), 256;
                        w.q.ptr(), key, value, w.mixed.ptr(), past as u32, decode_position)?;
                } else {
                    cuda_kernel!(cuda, "attention", (24, count as u32), 32;
                        w.q.ptr(), key, value, w.mixed.ptr(), past as u32, decode_position)?;
                }
                w.project(cuda, w.mixed.ptr(), HIDDEN, count, &[(&m.out, output)])?;
            }
            (Mixer::Delta(m), MixerPlan::Delta { history, state }) => {
                let MixerParameters::Delta(parameters) = &parameters.mixer else {
                    unreachable!("delta layers have device parameters")
                };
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
                if count >= 64 {
                    cuda_kernel!(cuda, "delta_prepare", grid(count * 96), 128;
                        a,b,scale,bias,count as u32)?;
                    cuda_kernel!(cuda, "delta_prefill_prepared", (96,4),32;
                        v,k,q,a,b,z,scale,bias,state.ptr(),w.mixed.ptr(),count as u32)?;
                } else if count > 1 {
                    cuda_kernel!(cuda, "delta_prefill", (96,1),128; v,k,q,a,b,z,scale,bias,state.ptr(),w.mixed.ptr(),count as u32)?;
                } else {
                    cuda_kernel!(cuda, "delta", (96,1),32; v,k,q,a,b,z,scale,bias,state.ptr(),w.mixed.ptr(),count as u32)?;
                }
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
            &cpu.forward(&mut cpu.session(2, short.len())?, &short)?,
            &gpu.forward(&mut gpu.session(2, short.len())?, &short)?,
        );

        // Leave one slot before the next capacity boundary to exercise graph recapture.
        let prefix: Vec<_> = (0..2 * ATTENTION_INITIAL_CAPACITY - 1)
            .map(|i| short[i % short.len()])
            .collect();
        let mut batch = gpu.session(2, prefix.len())?;
        let mut incremental = gpu.session(2, 0)?;
        let batched_logits = gpu.forward(&mut batch, &prefix)?;
        let mut logits = Vec::new();
        for token in &prefix {
            logits = gpu.forward(&mut incremental, &[*token])?;
        }
        assert_close(&batched_logits, &logits);
        let checkpoint = batch.checkpoint(prefix.len())?;
        let continuation = [901, 205, 73];
        let mut decode_logits = Vec::new();
        for token in continuation {
            decode_logits = gpu.decode(&mut batch, token)?;
            assert_close(&gpu.forward(&mut incremental, &[token])?, &decode_logits);
            if gpu.cuda.as_ref().unwrap().graphs_enabled() {
                assert!(batch.device.as_ref().unwrap().graph.is_some());
            }
        }
        // A two-token forward uses serial attention past the split-decode cutoff.
        let complete_prefix: Vec<_> = prefix.iter().copied().chain([continuation[0]]).collect();
        let mut serial = gpu.session(2, complete_prefix.len())?;
        gpu.forward(&mut serial, &complete_prefix)?;
        assert_close(
            &gpu.forward(&mut serial, &continuation[1..])?,
            &decode_logits,
        );
        batch.restore(&checkpoint)?;
        let mut branched = gpu.session(2, prefix.len())?;
        gpu.forward(&mut branched, &prefix)?;
        for token in [55, 900, 550] {
            assert_eq!(
                gpu.forward(&mut branched, &[token])?,
                gpu.decode(&mut batch, token)?,
            );
        }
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
