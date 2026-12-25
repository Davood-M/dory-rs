use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    path::Path,
};

#[derive(Deserialize)]
pub struct Index {
    weight_map: HashMap<String, String>,
}

impl Index {
    pub fn files(&self, directory: &Path) -> Result<Vec<(String, Mmap)>> {
        self.weight_map
            .values()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|name| {
                ensure!(
                    name.ends_with(".safetensors")
                        && Path::new(name).file_name().and_then(|s| s.to_str()) == Some(name),
                    "invalid shard name {name}"
                );
                let path = directory.join(name);
                let file = File::open(&path).with_context(|| format!("open {}", path.display()))?;
                // Checkpoint shards must remain unchanged for the lifetime of this mapping.
                let mapping = unsafe { MmapOptions::new().map(&file) }?;
                Ok((name.clone(), mapping))
            })
            .collect()
    }
}

pub struct Weights<'a> {
    pub index: Index,
    pub shards: HashMap<&'a str, SafeTensors<'a>>,
    pub backend: Backend,
}

pub enum Backend {
    Cpu,
    #[cfg(any(windows, target_os = "linux"))]
    Cuda(std::rc::Rc<crate::cuda::Cuda>),
}

impl Backend {
    pub fn init(name: &str) -> Result<Self> {
        match name {
            "cpu" => Ok(Self::Cpu),
            #[cfg(any(windows, target_os = "linux"))]
            "cuda" => Ok(Self::Cuda(crate::cuda::Cuda::new()?)),
            #[cfg(not(any(windows, target_os = "linux")))]
            "cuda" => bail!("this CUDA backend requires Windows or Linux"),
            _ => bail!("backend must be cpu or cuda"),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Data<'a> {
    Bf16(&'a [u16]),
    F32(&'a [f32]),
}

pub struct Matrix<'a> {
    data: Data<'a>,
    cols: usize,
    #[cfg(any(windows, target_os = "linux"))]
    device: Option<crate::cuda::Matrix>,
}

fn bf16(value: u16) -> f32 {
    f32::from_bits(u32::from(value) << 16)
}

pub fn dot(left: &[f32], right: &[f32]) -> f32 {
    dot_values(left, right, |v| v)
}

fn dot_values<T: Copy>(left: &[f32], right: &[T], convert: impl Fn(T) -> f32) -> f32 {
    let mut sums = [0.0; 8];
    let mut left_rows = left.chunks_exact(8);
    let mut right_rows = right.chunks_exact(8);
    for (a, b) in left_rows.by_ref().zip(right_rows.by_ref()) {
        for i in 0..8 {
            sums[i] += a[i] * convert(b[i]);
        }
    }
    let tail: f32 = left_rows
        .remainder()
        .iter()
        .zip(right_rows.remainder())
        .map(|(&a, &b)| a * convert(b))
        .sum();
    sums.iter().sum::<f32>() + tail
}

impl Matrix<'_> {
    #[cfg(any(windows, target_os = "linux"))]
    pub(crate) fn device(&self) -> Result<&crate::cuda::Matrix> {
        self.device.as_ref().context("missing CUDA matrix")
    }

    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>> {
        assert_eq!(input.len(), self.cols);
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(device) = &self.device {
            return device.run(input);
        }
        fn multiply<T: Copy + Sync>(
            data: &[T],
            cols: usize,
            input: &[f32],
            convert: impl Fn(T) -> f32 + Sync,
        ) -> Vec<f32> {
            if data.len() >= 262_144 {
                data.par_chunks_exact(cols)
                    .with_min_len(16)
                    .map(|row| dot_values(input, row, &convert))
                    .collect()
            } else {
                data.chunks_exact(cols)
                    .map(|row| dot_values(input, row, &convert))
                    .collect()
            }
        }
        Ok(match self.data {
            Data::Bf16(data) => multiply(data, self.cols, input, bf16),
            Data::F32(data) => multiply(data, self.cols, input, |v| v),
        })
    }

    pub fn row(&self, row: usize) -> Vec<f32> {
        let range = row * self.cols..(row + 1) * self.cols;
        match self.data {
            Data::Bf16(data) => data[range].iter().copied().map(bf16).collect(),
            Data::F32(data) => data[range].to_vec(),
        }
    }
}

pub struct Linear<'a> {
    pub matrix: Matrix<'a>,
    pub(crate) bias: Vec<f32>,
}

impl Linear<'_> {
    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>> {
        let mut out = self.matrix.run(input)?;
        for (value, bias) in out.iter_mut().zip(&self.bias) {
            *value += bias;
        }
        Ok(out)
    }

    pub fn project<const N: usize>(layers: [&Self; N], input: &[f32]) -> Result<[Vec<f32>; N]> {
        #[cfg(any(windows, target_os = "linux"))]
        if let Some(device) = layers
            .iter()
            .map(|layer| layer.matrix.device.as_ref())
            .collect::<Option<Vec<_>>>()
        {
            let output = crate::cuda::Matrix::project(&device, input)?;
            let mut offset = 0;
            return Ok(std::array::from_fn(|i| {
                let rows = device[i].rows();
                let mut values = output[offset..offset + rows].to_vec();
                offset += rows;
                for (value, bias) in values.iter_mut().zip(&layers[i].bias) {
                    *value += bias;
                }
                values
            }));
        }
        let mut output = std::array::from_fn(|_| Vec::new());
        for (result, layer) in output.iter_mut().zip(layers) {
            *result = layer.run(input)?;
        }
        Ok(output)
    }
}

impl<'a> Weights<'a> {
    fn data(&self, name: &str, shape: &[usize]) -> Result<Data<'a>> {
        let shard = self
            .index
            .weight_map
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        let tensor = self
            .shards
            .get(shard.as_str())
            .with_context(|| format!("missing shard {shard}"))?
            .tensor(name)
            .with_context(|| name.to_owned())?;
        ensure!(
            tensor.shape() == shape,
            "{name}: expected {shape:?}, found {:?}",
            tensor.shape()
        );
        let data = tensor.data();
        match tensor.dtype() {
            Dtype::BF16 => Ok(Data::Bf16(
                bytemuck::try_cast_slice(data).map_err(|e| anyhow::anyhow!("{name}: {e}"))?,
            )),
            Dtype::F32 => Ok(Data::F32(
                bytemuck::try_cast_slice(data).map_err(|e| anyhow::anyhow!("{name}: {e}"))?,
            )),
            dtype => bail!("{name}: unsupported dtype {dtype:?}"),
        }
    }

    pub fn vector(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        Ok(match self.data(name, shape)? {
            Data::Bf16(data) => data.iter().copied().map(bf16).collect(),
            Data::F32(data) => data.to_vec(),
        })
    }

    pub fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix<'a>> {
        let data = self.data(name, &[rows, cols])?;
        Ok(Matrix {
            data,
            cols,
            #[cfg(any(windows, target_os = "linux"))]
            device: match (&self.backend, data) {
                (Backend::Cuda(cuda), Data::Bf16(values))
                    if ((cuda.resident()
                        && (!name.contains(".loop_conditioning.")
                            || name.ends_with("up_proj.weight")
                            || name.ends_with("down_proj.weight"))
                        && !name.starts_with("model.loop_"))
                        || (cols >= 1024 && rows >= 512))
                        && name != "model.embed_tokens.weight" =>
                {
                    Some(
                        crate::cuda::Matrix::new(cuda, values, rows, cols)
                            .with_context(|| format!("upload {name}"))?,
                    )
                }
                _ => None,
            },
        })
    }

    pub fn linear(
        &self,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<Linear<'a>> {
        Ok(Linear {
            matrix: self.matrix(&format!("{name}.weight"), output, input)?,
            bias: if bias {
                self.vector(&format!("{name}.bias"), &[output])?
            } else {
                Vec::new()
            },
        })
    }
}
