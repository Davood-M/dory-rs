use anyhow::{Context, Result, ensure};
use libloading::Library;
#[cfg(windows)]
use libloading::os::windows::{LOAD_LIBRARY_SEARCH_SYSTEM32, Library as WindowsLibrary};
use std::{
    cell::Cell,
    collections::HashMap,
    ffi::{c_char, c_void},
    mem::size_of_val,
    ptr::null_mut,
    rc::Rc,
};

mod blas;
mod graph;
#[cfg(target_os = "linux")]
mod mapped;
use blas::Blas;
use graph::GraphDriver;
pub(crate) use graph::GraphExec;
#[cfg(target_os = "linux")]
use mapped::{MappedWeights, WeightBudget};

type Handle = *mut c_void;
pub(crate) type DevicePtr = u64;

#[cfg(windows)]
fn load_driver_library() -> Result<Library, libloading::Error> {
    // System32 contains the installed NVIDIA driver for this process architecture.
    unsafe { WindowsLibrary::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32) }
        .map(Library::from)
}

#[cfg(target_os = "linux")]
fn load_driver_library() -> Result<Library, libloading::Error> {
    unsafe { Library::new("libcuda.so.1") }
}

macro_rules! driver {
    ($($name:ident : $symbol:literal ($($arg:ty),*);)+) => {
        struct Driver {
            _library: Library,
            graphs: Option<GraphDriver>,
            $($name: unsafe extern "system" fn($($arg),*) -> i32,)+
        }

        impl Driver {
            fn load() -> Result<Self> {
                let library = load_driver_library().context("load the NVIDIA CUDA driver")?;
                Ok(unsafe {
                    Self {
                        graphs: if std::env::var_os("DORY_CUDA_GRAPHS").is_some_and(|value| value == "0") {
                            None
                        } else {
                            GraphDriver::load(&library).ok()
                        },
                        $($name: *library.get(concat!($symbol, "\0").as_bytes())
                            .context(concat!("resolve ", $symbol))?,)+
                        _library: library,
                    }
                })
            }
        }
    };
}

driver! {
    init: "cuInit"(u32);
    device: "cuDeviceGet"(*mut i32, i32);
    name: "cuDeviceGetName"(*mut c_char, i32, i32);
    create: "cuCtxCreate_v2"(*mut Handle, u32, i32);
    destroy: "cuCtxDestroy_v2"(Handle);
    module: "cuModuleLoadData"(*mut Handle, *const c_void);
    function: "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    alloc: "cuMemAlloc_v2"(*mut DevicePtr, usize);
    free: "cuMemFree_v2"(DevicePtr);
    upload: "cuMemcpyHtoD_v2"(DevicePtr, *const c_void, usize);
    download: "cuMemcpyDtoH_v2"(*mut c_void, DevicePtr, usize);
    copy: "cuMemcpyDtoD_v2"(DevicePtr, DevicePtr, usize);
    zero: "cuMemsetD32_v2"(DevicePtr, u32, usize);
    launch: "cuLaunchKernel"(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut *mut c_void, *mut *mut c_void);
}

fn check(code: i32, operation: &str) -> Result<()> {
    ensure!(code == 0, "{operation} failed with CUDA error {code}");
    Ok(())
}

struct ContextHandle {
    driver: Driver,
    handle: Handle,
    capture_stream: Cell<Handle>,
    graph_replayed: Cell<bool>,
}

impl Drop for ContextHandle {
    fn drop(&mut self) {
        // The context also owns the JIT module.
        unsafe { (self.driver.destroy)(self.handle) };
    }
}

pub(crate) struct Buffer {
    context: Rc<ContextHandle>,
    ptr: DevicePtr,
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { (self.context.driver.free)(self.ptr) };
    }
}

impl Buffer {
    fn new(context: &Rc<ContextHandle>, bytes: usize) -> Result<Self> {
        ensure!(
            context.capture_stream.get().is_null(),
            "cannot allocate CUDA memory during graph capture"
        );
        let mut ptr = 0;
        check(
            unsafe { (context.driver.alloc)(&mut ptr, bytes) },
            "allocate device memory",
        )?;
        Ok(Self {
            context: Rc::clone(context),
            ptr,
        })
    }

    pub(crate) fn upload<T>(&self, data: &[T]) -> Result<()> {
        ensure!(
            self.context.capture_stream.get().is_null(),
            "upload input before capturing a CUDA graph"
        );
        check(
            unsafe {
                (self.context.driver.upload)(self.ptr, data.as_ptr().cast(), size_of_val(data))
            },
            "copy to device",
        )
    }

    pub(crate) fn ptr(&self) -> DevicePtr {
        self.ptr
    }
}

// The CLI and serial server keep the CUDA context current on the thread that created it.
pub struct Cuda {
    blas: Option<Blas>,
    n1x_gemm: bool,
    context: Rc<ContextHandle>,
    kernel: Handle,
    kernels: HashMap<&'static str, Handle>,
    input: Buffer,
    output: Buffer,
    #[cfg(target_os = "linux")]
    weight_budget: Option<WeightBudget>,
}

impl Cuda {
    pub fn new() -> Result<Rc<Self>> {
        let driver = Driver::load()?;
        #[cfg(target_os = "linux")]
        let weight_budget = WeightBudget::load(&driver._library)?;
        let flags = 0;
        #[cfg(target_os = "linux")]
        let flags = if weight_budget.is_some() {
            mapped::CTX_MAP_HOST
        } else {
            flags
        };
        let mut device = 0;
        let mut name = [0u8; 128];
        let mut handle = null_mut();
        unsafe {
            check((driver.init)(0), "initialize CUDA")?;
            check((driver.device)(&mut device, 0), "select CUDA device 0")?;
            check(
                (driver.name)(name.as_mut_ptr().cast(), name.len() as i32, device),
                "read CUDA device name",
            )?;
            check(
                (driver.create)(&mut handle, flags, device),
                "create CUDA context",
            )?;
        }
        let context = Rc::new(ContextHandle {
            driver,
            handle,
            capture_stream: Cell::new(null_mut()),
            graph_replayed: Cell::new(false),
        });
        let ptx = concat!(include_str!("matvec.ptx"), "\0");
        let (mut module, mut kernel) = (null_mut(), null_mut());
        unsafe {
            check(
                (context.driver.module)(&mut module, ptx.as_ptr().cast()),
                "JIT compile BF16 matvec",
            )?;
            check(
                (context.driver.function)(&mut kernel, module, c"matvec".as_ptr()),
                "find CUDA matvec kernel",
            )?;
        }
        let name = String::from_utf8_lossy(&name);
        let name = name.trim_end_matches('\0');
        eprintln!("CUDA device: {name}");
        let mut kernels = HashMap::new();
        let mut device_module = null_mut();
        let ptx = concat!(include_str!("dory_kernels.ptx"), "\0");
        let code = unsafe { (context.driver.module)(&mut device_module, ptx.as_ptr().cast()) };
        if code == 0 {
            for name in [
                "pack",
                "gemm",
                "gemm_tiled",
                "gemm_n1x_mlp",
                "merge_products",
                "merge_relu_squared_pack",
                "matvec_decode",
                "rms",
                "add",
                "activate",
                "blend",
                "attention",
                "attention_split",
                "attention_prefill_tile",
                "append_kv",
                "convolve",
                "l2",
                "delta",
                "delta_prepare",
                "delta_prefill",
                "delta_prefill_prepared",
            ] {
                let cname = std::ffi::CString::new(name)?;
                let mut f = null_mut();
                check(
                    unsafe { (context.driver.function)(&mut f, device_module, cname.as_ptr()) },
                    name,
                )?;
                kernels.insert(name, f);
            }
        } else {
            eprintln!(
                "Device-resident kernels unavailable (CUDA error {code}). Using CUDA projections with host state."
            );
        }
        let blas = if kernels.is_empty() {
            None
        } else {
            Blas::load()?
        };
        if blas.is_some() {
            eprintln!("cuBLAS prefill enabled (BF16 weights, two activation terms)");
        }
        let n1x_gemm = blas.is_some()
            && name.starts_with("NVIDIA RTX Spark N1X")
            && std::env::var_os("DORY_N1X_GEMM").is_some_and(|setting| setting == "1");
        if n1x_gemm {
            eprintln!("N1X CUDA GEMM enabled for long MLP batches");
        }
        Ok(Rc::new(Self {
            blas,
            n1x_gemm,
            input: Buffer::new(&context, 12_288 * size_of::<f32>())?,
            output: Buffer::new(&context, crate::model::VOCAB * size_of::<f32>())?,
            context,
            kernel,
            kernels,
            #[cfg(target_os = "linux")]
            weight_budget,
        }))
    }

    pub(crate) fn resident(&self) -> bool {
        !self.kernels.is_empty()
    }

    pub(crate) fn blas_prefill(&self) -> bool {
        self.blas.is_some()
    }

    pub(crate) fn n1x_mlp(&self, count: usize) -> bool {
        self.n1x_gemm && count >= 448
    }

    pub(crate) fn graphs_enabled(&self) -> bool {
        self.context.driver.graphs.is_some()
    }

    pub(crate) fn capture_graph(&self, record: impl FnOnce() -> Result<()>) -> Result<GraphExec> {
        GraphExec::capture(&self.context, record)
    }

    pub(crate) fn allocate(&self, bytes: usize) -> Result<Buffer> {
        Buffer::new(&self.context, bytes)
    }

    pub(crate) fn floats(&self, data: &[f32]) -> Result<Buffer> {
        let buffer = self.allocate(size_of_val(data))?;
        buffer.upload(data)?;
        Ok(buffer)
    }

    pub(crate) fn zero_floats(&self, elements: usize) -> Result<Buffer> {
        let buffer = self.allocate(elements * 4)?;
        check(
            unsafe { (self.context.driver.zero)(buffer.ptr, 0, elements) },
            "zero CUDA state",
        )?;
        Ok(buffer)
    }

    pub(crate) fn copy(&self, dst: DevicePtr, src: DevicePtr, elements: usize) -> Result<()> {
        let stream = self.context.capture_stream.get();
        if !stream.is_null() {
            let api = self
                .context
                .driver
                .graphs
                .as_ref()
                .expect("active graph capture");
            return api.copy(dst, src, elements * size_of::<f32>(), stream);
        }
        check(
            unsafe { (self.context.driver.copy)(dst, src, elements * 4) },
            "copy CUDA state",
        )
    }

    pub(crate) fn download(&self, src: DevicePtr, elements: usize) -> Result<Vec<f32>> {
        ensure!(
            self.context.capture_stream.get().is_null(),
            "download output after replaying a CUDA graph"
        );
        let mut out = vec![0.0; elements];
        check(
            unsafe { (self.context.driver.download)(out.as_mut_ptr().cast(), src, elements * 4) },
            "download CUDA output",
        )?;
        Ok(out)
    }

    pub(crate) fn dispatch(
        &self,
        name: &'static str,
        grid: (u32, u32),
        threads: u32,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        let kernel = self.kernels.get(name).context("missing device kernel")?;
        self.launch(*kernel, name, grid, threads, args)
    }

    fn launch(
        &self,
        kernel: Handle,
        name: &str,
        grid: (u32, u32),
        threads: u32,
        args: &mut [*mut c_void],
    ) -> Result<()> {
        check(
            unsafe {
                (self.context.driver.launch)(
                    kernel,
                    grid.0,
                    grid.1,
                    1,
                    threads,
                    1,
                    1,
                    0,
                    self.context.capture_stream.get(),
                    args.as_mut_ptr(),
                    null_mut(),
                )
            },
            name,
        )
    }
}

macro_rules! cuda_kernel {
    ($cuda:expr, $name:literal, $grid:expr, $threads:expr; $($arg:expr),+ $(,)?) => {
        $cuda.dispatch($name, $grid, $threads, &mut [
            $(std::ptr::from_ref(&($arg)).cast_mut().cast::<std::ffi::c_void>()),+
        ])
    };
}
pub(crate) use cuda_kernel;

enum MatrixWeights {
    Device(Buffer),
    #[cfg(target_os = "linux")]
    Mapped(MappedWeights),
}

impl MatrixWeights {
    fn upload(cuda: &Cuda, weights: &[u16]) -> Result<Self> {
        #[cfg(target_os = "linux")]
        if let Some(budget) = &cuda.weight_budget {
            return budget.upload(&cuda.context, weights);
        }
        Self::device(&cuda.context, weights)
    }

    fn device(context: &Rc<ContextHandle>, weights: &[u16]) -> Result<Self> {
        let buffer = Buffer::new(context, size_of_val(weights))?;
        buffer.upload(weights)?;
        Ok(Self::Device(buffer))
    }

    fn ptr(&self) -> DevicePtr {
        match self {
            Self::Device(weights) => weights.ptr(),
            #[cfg(target_os = "linux")]
            Self::Mapped(weights) => weights.device_ptr,
        }
    }
}

pub struct Matrix {
    cuda: Rc<Cuda>,
    weights: MatrixWeights,
    rows: u32,
    columns: u32,
}

impl Matrix {
    pub fn new(cuda: &Rc<Cuda>, weights: &[u16], rows: usize, columns: usize) -> Result<Self> {
        ensure!(
            columns > 0 && columns <= 12_288 && columns.is_multiple_of(128),
            "unsupported CUDA matrix width {columns}"
        );
        ensure!(
            rows <= crate::model::VOCAB,
            "unsupported CUDA row count {rows}"
        );
        Ok(Self {
            cuda: Rc::clone(cuda),
            weights: MatrixWeights::upload(cuda, weights)?,
            rows: rows as u32,
            columns: columns as u32,
        })
    }

    pub fn run(&self, input: &[f32]) -> Result<Vec<f32>> {
        Self::project(&[self], input)
    }

    /// Projections of the same input share one upload and one download.
    pub fn project(matrices: &[&Self], input: &[f32]) -> Result<Vec<f32>> {
        let cuda = &matrices[0].cuda;
        let rows: usize = matrices.iter().map(|matrix| matrix.rows()).sum();
        assert!(rows <= crate::model::VOCAB);
        assert!(
            matrices
                .iter()
                .all(|m| m.columns as usize == input.len() && Rc::ptr_eq(cuda, &m.cuda))
        );
        cuda.input.upload(input)?;
        let mut offset = 0;
        for matrix in matrices {
            matrix.launch(cuda.input.ptr, cuda.output.ptr + offset as u64)?;
            offset += matrix.rows() * size_of::<f32>();
        }
        let mut output = vec![0.0; rows];
        check(
            unsafe {
                (cuda.context.driver.download)(
                    output.as_mut_ptr().cast(),
                    cuda.output.ptr,
                    size_of_val(output.as_slice()),
                )
            },
            "copy projection from device",
        )?;
        Ok(output)
    }

    pub fn rows(&self) -> usize {
        self.rows as usize
    }

    pub(crate) fn launch(&self, input: DevicePtr, destination: DevicePtr) -> Result<()> {
        let weights = self.weights.ptr();
        let mut params = [
            (&raw const weights).cast_mut().cast(),
            (&raw const input).cast_mut().cast(),
            (&raw const destination).cast_mut().cast(),
            (&raw const self.rows).cast_mut().cast(),
            (&raw const self.columns).cast_mut().cast(),
        ];
        self.cuda.launch(
            self.cuda.kernel,
            "BF16 matvec",
            (self.rows.div_ceil(4), 1),
            128,
            &mut params,
        )
    }

    pub(crate) fn launch_decode(&self, input: DevicePtr, destination: DevicePtr) -> Result<()> {
        cuda_kernel!(self.cuda, "matvec_decode", (self.rows, 1), 256;
            self.weights.ptr(), input, destination, self.rows, self.columns)
    }

    pub(crate) fn joined_product(
        &self,
        input: DevicePtr,
        scratch: DevicePtr,
        padded: u32,
    ) -> Result<Option<DevicePtr>> {
        #[cfg(target_os = "linux")]
        if matches!(self.weights, MatrixWeights::Mapped(_)) {
            return Ok(None);
        }
        let Some(blas) = &self.cuda.blas else {
            return Ok(None);
        };
        blas.project(
            self.weights.ptr(),
            input,
            scratch,
            self.rows,
            self.columns,
            padded as usize,
        )?;
        Ok(Some(scratch + u64::from(self.rows * padded) * 4))
    }

    pub(crate) fn n1x_mlp_pack(
        &self,
        hi: DevicePtr,
        lo: DevicePtr,
        packed: DevicePtr,
        padded: u32,
    ) -> Result<()> {
        debug_assert_eq!((self.rows, self.columns), (12_288, 3072));
        cuda_kernel!(self.cuda, "gemm_n1x_mlp", (self.rows.div_ceil(128), padded.div_ceil(64)), 256;
            hi, lo, self.weights.ptr(), packed, self.columns, self.rows, padded)
    }

    pub(crate) fn batched(
        &self,
        hi: DevicePtr,
        lo: DevicePtr,
        output: DevicePtr,
        count: usize,
        joined: Option<DevicePtr>,
    ) -> Result<()> {
        let padded = (count as u32).next_multiple_of(16);
        let tiled = count >= 16 && self.rows >= 512 && self.columns >= 512;
        let skinny = count >= 64 && self.rows >= 96 && self.columns >= 256;
        let aligned = self.rows.is_multiple_of(16);
        // The low-rank adapter expansion has a short inner dimension.
        // Its tiled kernel finishes with one output write.
        let adapter_up = count >= 64 && self.rows == 3072 && self.columns == 256;
        if aligned
            && self.rows <= 12_288
            && (tiled || skinny)
            && !adapter_up
            && let Some(scratch) = joined
            && let Some(low) = self.joined_product(hi, scratch, padded)?
        {
            let quads = self.rows * count as u32 / 4;
            return cuda_kernel!(self.cuda, "merge_products", (quads.div_ceil(128), 1), 128;
                output, scratch, low, quads);
        }
        if aligned && (tiled || adapter_up) {
            return cuda_kernel!(self.cuda, "gemm_tiled", (self.rows.div_ceil(64), padded.div_ceil(64)), 256;
                hi, lo, self.weights.ptr(), output, self.columns, self.rows, padded);
        }
        cuda_kernel!(self.cuda, "gemm", (self.rows.div_ceil(64), (count as u32).div_ceil(16)), 128;
            hi, lo, self.weights.ptr(), output, self.columns, self.rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the NVIDIA CUDA driver and a GPU"]
    fn n1x_fused_gemm_matches_padded_reference() -> Result<()> {
        let cuda = Cuda::new()?;
        let (rows, width, count, padded) = (384u32, 256u32, 138u32, 144u32);
        let weights: Vec<_> = (0..rows * width)
            .map(|i| ((((i % 41) as f32 - 20.0) * 0.023).to_bits() >> 16) as u16)
            .collect();
        let matrix = Matrix::new(&cuda, &weights, rows as usize, width as usize)?;
        let values: Vec<_> = (0..count * width)
            .map(|i| ((i % 127) as f32 - 63.0) * 0.00671)
            .collect();
        let input = cuda.floats(&values)?;
        let packed = cuda.allocate((padded * width * 4) as usize)?;
        let hi = packed.ptr();
        let lo = hi + u64::from(padded * width * 2);
        let elements = (padded * rows) as usize;
        let products = cuda.allocate(elements * 4)?;
        let reference = cuda.allocate(elements * 4)?;
        let result = cuda.allocate(elements * 4)?;
        cuda_kernel!(cuda, "pack", ((padded * width).div_ceil(128), 1), 128;
            input.ptr(), hi, lo, count * width, padded * width)?;
        cuda_kernel!(cuda, "gemm_tiled", (rows.div_ceil(64), padded.div_ceil(64)), 256;
            hi, lo, matrix.weights.ptr(), products.ptr(), width, rows, padded)?;
        cuda_kernel!(cuda, "activate", ((count * rows).div_ceil(128), 1), 128;
            products.ptr(), 0u64, rows, count * rows)?;
        let minor = reference.ptr() + u64::from(padded * rows * 2);
        cuda_kernel!(cuda, "pack", ((padded * rows).div_ceil(128), 1), 128;
            products.ptr(), reference.ptr(), minor, count * rows, padded * rows)?;
        let bits = |ptr| -> Result<Vec<_>> {
            Ok(cuda
                .download(ptr, elements)?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        cuda_kernel!(cuda, "gemm_n1x_mlp", (rows.div_ceil(128), padded.div_ceil(64)), 256;
            hi, lo, matrix.weights.ptr(), result.ptr(), width, rows, padded)?;
        assert_eq!(bits(result.ptr())?, bits(reference.ptr())?);
        Ok(())
    }

    #[test]
    #[ignore = "requires the NVIDIA CUDA driver and a GPU"]
    fn fused_mlp_pack_matches_separate_kernels() -> Result<()> {
        let cuda = Cuda::new()?;
        let (count, padded) = (52u32, 64u32);
        let high: Vec<_> = (0..count).map(|i| (i as f32 - 21.0) / 7.0).collect();
        let low: Vec<_> = (0..count).map(|i| (i as f32 - 32.0) / 1829.0).collect();
        let product_hi = cuda.floats(&high)?;
        let product_lo = cuda.floats(&low)?;
        let merged = cuda.allocate(count as usize * 4)?;
        let reference = cuda.allocate(padded as usize * 4)?;
        let fused = cuda.allocate(padded as usize * 4)?;
        let (reference_hi, fused_hi) = (reference.ptr(), fused.ptr());
        let (reference_lo, fused_lo) = (
            reference_hi + u64::from(padded) * 2,
            fused_hi + u64::from(padded) * 2,
        );
        cuda_kernel!(cuda, "merge_products", (1, 1), 128;
            merged.ptr(), product_hi.ptr(), product_lo.ptr(), count / 4)?;
        cuda_kernel!(cuda, "activate", (1, 1), 128; merged.ptr(), 0u64, count, count)?;
        cuda_kernel!(cuda, "pack", (1, 1), 128;
            merged.ptr(), reference_hi, reference_lo, count, padded)?;
        cuda_kernel!(cuda, "merge_relu_squared_pack", (1, 1), 128;
            product_hi.ptr(), product_lo.ptr(), fused_hi, fused_lo, count / 4, padded / 4)?;
        let bits = |ptr| -> Result<Vec<_>> {
            Ok(cuda
                .download(ptr, padded as usize)?
                .into_iter()
                .map(f32::to_bits)
                .collect())
        };
        assert_eq!(bits(reference_hi)?, bits(fused_hi)?);
        Ok(())
    }

    #[test]
    #[ignore = "requires the NVIDIA CUDA driver and a GPU"]
    fn matvec_matches_scalar_reference() -> Result<()> {
        let rows = 5;
        let columns = 384;
        let weights: Vec<_> = (0..rows * columns)
            .map(|i| (i % 23) as f32 - 11.0)
            .collect();
        let bf16: Vec<_> = weights.iter().map(|w| (w.to_bits() >> 16) as u16).collect();
        let input: Vec<_> = (0..columns).map(|i| (i % 13) as f32 - 6.0).collect();
        let reference: Vec<f32> = weights
            .chunks_exact(columns)
            .map(|row| row.iter().zip(&input).map(|(a, b)| a * b).sum())
            .collect();
        let cuda = Cuda::new()?;
        let matrix = Matrix::new(&cuda, &bf16, rows, columns)?;
        assert_eq!(matrix.run(&input)?, reference);
        assert_eq!(
            Matrix::project(&[&matrix, &matrix], &input)?,
            reference.repeat(2)
        );
        if cuda.resident() {
            let device_input = cuda.floats(&input)?;
            let device_output = cuda.zero_floats(rows)?;
            matrix.launch_decode(device_input.ptr(), device_output.ptr())?;
            assert_eq!(cuda.download(device_output.ptr(), rows)?, reference);
        }
        Ok(())
    }
}
