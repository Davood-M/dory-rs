use crate::weights::{Linear, Weights, dot};
use anyhow::Result;
use rayon::prelude::*;

pub const HIDDEN: usize = 3072;
pub const EPS: f32 = 1e-5;
const MLP: usize = 12288;
const QUERY_HEADS: usize = 24;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
pub(crate) const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
const KEY_HEADS: usize = 8;
const VALUE_HEADS: usize = 96;
const KEY_DIM: usize = 64;
const VALUE_DIM: usize = 32;
const KEY_WIDTH: usize = KEY_HEADS * KEY_DIM;
const VALUE_WIDTH: usize = VALUE_HEADS * VALUE_DIM;
const STEPS: usize = 3;
const KERNEL: usize = 4;
const CHANNELS: usize = STEPS * VALUE_WIDTH + (STEPS + 1) * KEY_WIDTH;

pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

fn rms_scale(input: &[f32]) -> f32 {
    (dot(input, input) / input.len() as f32 + EPS)
        .sqrt()
        .recip()
}

pub fn rms_norm(input: &[f32], weight: &[f32]) -> Vec<f32> {
    let scale = rms_scale(input);
    input
        .iter()
        .zip(weight)
        .map(|(x, w)| x * scale * w)
        .collect()
}

pub enum Mixer<'a> {
    Mlp { up: Linear<'a>, down: Linear<'a> },
    Attention(Attention<'a>),
    Delta(Delta<'a>),
}

pub enum MixerState {
    Mlp,
    Attention { key: Vec<f32>, value: Vec<f32> },
    Delta { conv: Vec<f32>, memory: Vec<f32> },
}

impl<'a> Mixer<'a> {
    pub fn load(w: &Weights<'a>, name: &str, kind: &str) -> Result<Self> {
        let linear = |key, input, output| w.linear(&format!("{name}.{key}"), input, output, false);
        Ok(match kind {
            "mlp" => Self::Mlp {
                up: linear("up_proj", HIDDEN, MLP)?,
                down: linear("down_proj", MLP, HIDDEN)?,
            },
            "full_attention" => Self::Attention(Attention {
                q: linear("q_proj", HIDDEN, QUERY_HEADS * HEAD_DIM)?,
                k: linear("k_proj", HIDDEN, KV_HEADS * HEAD_DIM)?,
                v: linear("v_proj", HIDDEN, KV_HEADS * HEAD_DIM)?,
                out: linear("o_proj", QUERY_HEADS * HEAD_DIM, HIDDEN)?,
            }),
            "linear_attention" => Self::Delta(Delta {
                q: linear("q_proj", HIDDEN, KEY_WIDTH)?,
                k: linear("k_proj", HIDDEN, STEPS * KEY_WIDTH)?,
                v: linear("v_proj", HIDDEN, STEPS * VALUE_WIDTH)?,
                z: linear("z_proj", HIDDEN, VALUE_WIDTH)?,
                a: linear("a_proj", HIDDEN, VALUE_HEADS)?,
                b: linear("b_proj", HIDDEN, STEPS * VALUE_HEADS)?,
                out: linear("out_proj", VALUE_WIDTH, HIDDEN)?,
                conv: w.vector(&format!("{name}.conv1d.weight"), &[CHANNELS, 1, KERNEL])?,
                norm: w.vector(&format!("{name}.norm.weight"), &[VALUE_WIDTH])?,
                decay_scale: w
                    .vector(&format!("{name}.A_log"), &[VALUE_HEADS])?
                    .into_iter()
                    .map(f32::exp)
                    .collect(),
                decay_bias: w.vector(&format!("{name}.dt_bias"), &[VALUE_HEADS])?,
            }),
            _ => anyhow::bail!("unsupported layer {kind}"),
        })
    }

    pub fn state(&self) -> MixerState {
        match self {
            Self::Mlp { .. } => MixerState::Mlp,
            Self::Attention(_) => MixerState::Attention {
                key: Vec::new(),
                value: Vec::new(),
            },
            Self::Delta(_) => MixerState::Delta {
                conv: vec![0.0; CHANNELS * (KERNEL - 1)],
                memory: vec![0.0; VALUE_HEADS * KEY_DIM * VALUE_DIM],
            },
        }
    }

    pub fn run(&self, input: &[f32], state: &mut MixerState) -> Result<Vec<f32>> {
        match (self, state) {
            (Self::Mlp { up, down }, MixerState::Mlp) => {
                let mut hidden = up.run(input)?;
                for x in &mut hidden {
                    *x = x.max(0.0).powi(2);
                }
                down.run(&hidden)
            }
            (Self::Attention(layer), MixerState::Attention { key, value }) => {
                layer.run(input, key, value)
            }
            (Self::Delta(layer), MixerState::Delta { conv, memory }) => {
                layer.run(input, conv, memory)
            }
            _ => unreachable!("mixer state is paired with its layer at session creation"),
        }
    }
}

pub struct Attention<'a> {
    pub(crate) q: Linear<'a>,
    pub(crate) k: Linear<'a>,
    pub(crate) v: Linear<'a>,
    pub(crate) out: Linear<'a>,
}

impl Attention<'_> {
    fn run(&self, input: &[f32], keys: &mut Vec<f32>, values: &mut Vec<f32>) -> Result<Vec<f32>> {
        let [query, key, value] = Linear::project([&self.q, &self.k, &self.v], input)?;
        keys.extend(key);
        values.extend(value);
        let stride = KV_WIDTH;
        let scale = (HEAD_DIM as f32).sqrt().recip();
        let mut output = vec![0.; QUERY_HEADS * HEAD_DIM];
        output
            .par_chunks_mut(HEAD_DIM)
            .zip(query.par_chunks(HEAD_DIM))
            .enumerate()
            .for_each(|(head, (output, query))| {
                let offset = (head / (QUERY_HEADS / KV_HEADS)) * HEAD_DIM;
                let mut scores: Vec<_> = keys
                    .chunks_exact(stride)
                    .map(|key| dot(query, &key[offset..offset + HEAD_DIM]) * scale)
                    .collect();
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0.;
                for score in &mut scores {
                    *score = (*score - max).exp();
                    total += *score;
                }
                for (value, score) in values.chunks_exact(stride).zip(scores) {
                    for (out, value) in output.iter_mut().zip(&value[offset..offset + HEAD_DIM]) {
                        *out += (score / total) * value;
                    }
                }
            });
        self.out.run(&output)
    }
}

pub struct Delta<'a> {
    pub(crate) q: Linear<'a>,
    pub(crate) k: Linear<'a>,
    pub(crate) v: Linear<'a>,
    pub(crate) z: Linear<'a>,
    pub(crate) a: Linear<'a>,
    pub(crate) b: Linear<'a>,
    pub(crate) out: Linear<'a>,
    pub(crate) conv: Vec<f32>,
    pub(crate) norm: Vec<f32>,
    pub(crate) decay_scale: Vec<f32>,
    pub(crate) decay_bias: Vec<f32>,
}

impl Delta<'_> {
    fn run(&self, input: &[f32], history: &mut [f32], memory: &mut [f32]) -> Result<Vec<f32>> {
        let [mut mixed, key, query, gate] =
            Linear::project([&self.v, &self.k, &self.q, &self.z], input)?;
        mixed.extend(key);
        mixed.extend(query);
        for ((value, history), kernel) in mixed
            .iter_mut()
            .zip(history.chunks_exact_mut(KERNEL - 1))
            .zip(self.conv.chunks_exact(KERNEL))
        {
            let next = *value;
            *value = silu(dot(history, &kernel[..KERNEL - 1]) + next * kernel[KERNEL - 1]);
            history.copy_within(1.., 0);
            history[KERNEL - 2] = next;
        }

        let (values, key_query) = mixed.split_at_mut(STEPS * VALUE_WIDTH);
        let (keys, query) = key_query.split_at_mut(STEPS * KEY_WIDTH);
        for head in keys
            .chunks_exact_mut(KEY_DIM)
            .chain(query.chunks_exact_mut(KEY_DIM))
        {
            let scale = (dot(head, head) + 1e-6).sqrt().recip();
            for x in head {
                *x *= scale;
            }
        }
        let a = self.a.run(input)?;
        let beta = self.b.run(input)?;
        let mut output = vec![0.; VALUE_WIDTH];
        let (decay_scale, decay_bias) = (&self.decay_scale, &self.decay_bias);
        memory
            .par_chunks_exact_mut(KEY_DIM * VALUE_DIM)
            .zip(output.par_chunks_exact_mut(VALUE_DIM))
            .enumerate()
            .for_each(|(head, (memory, output))| {
                let decay = (-decay_scale[head] * softplus(a[head] + decay_bias[head])).exp();
                for x in &mut *memory {
                    *x *= decay;
                }
                let key_offset = (head / (VALUE_HEADS / KEY_HEADS)) * KEY_DIM;
                for step in 0..STEPS {
                    let k = step * KEY_WIDTH + key_offset;
                    let v = step * VALUE_WIDTH + head * VALUE_DIM;
                    let key = &keys[k..k + KEY_DIM];
                    let value = &values[v..v + VALUE_DIM];
                    delta_update(memory, key, value, sigmoid(beta[step * VALUE_HEADS + head]));
                }
                let scale = (KEY_DIM as f32).sqrt().recip();
                for (row, &q) in memory
                    .chunks_exact(VALUE_DIM)
                    .zip(&query[key_offset..key_offset + KEY_DIM])
                {
                    for (out, &x) in output.iter_mut().zip(row) {
                        *out += (q * scale) * x;
                    }
                }
            });

        for (x, gate) in output.iter_mut().zip(gate) {
            *x *= silu(gate);
        }
        for group in output.chunks_exact_mut(VALUE_WIDTH / KEY_HEADS) {
            let scale = rms_scale(group);
            for x in group {
                *x *= scale;
            }
        }
        for (x, weight) in output.iter_mut().zip(&self.norm) {
            *x *= weight;
        }
        self.out.run(&output)
    }
}

fn delta_update(state: &mut [f32], key: &[f32], value: &[f32], beta: f32) {
    let mut correction = [0.; VALUE_DIM];
    for (row, &k) in state.chunks_exact(VALUE_DIM).zip(key) {
        for (predicted, &s) in correction.iter_mut().zip(row) {
            *predicted += k * s;
        }
    }
    for (predicted, &v) in correction.iter_mut().zip(value) {
        *predicted = beta * (v - *predicted);
    }
    for (row, &k) in state.chunks_exact_mut(VALUE_DIM).zip(key) {
        for (s, &change) in row.iter_mut().zip(&correction) {
            *s += k * change;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_update_moves_memory_projection_toward_value() {
        let mut state = vec![0.; 2 * VALUE_DIM];
        state[..VALUE_DIM].fill(2.);
        state[VALUE_DIM..].fill(7.);
        delta_update(&mut state, &[1., 0.], &[6.; VALUE_DIM], 0.5);
        assert_eq!(&state[..VALUE_DIM], &[4.; VALUE_DIM]);
        assert_eq!(&state[VALUE_DIM..], &[7.; VALUE_DIM]);
    }
}
