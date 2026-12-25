use super::{DevicePtr, Handle};
use anyhow::{Context, Result, ensure};
use libloading::Library;
#[cfg(windows)]
use libloading::os::windows::{
    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, Library as WindowsLibrary,
};
use std::{ffi::c_void, path::Path, ptr::null_mut};

const OP_N: i32 = 0;
const OP_T: i32 = 1;
const BF16: i32 = 14;
const F32: i32 = 0;
const COMPUTE_F32: i32 = 68;
const DEFAULT_GEMM: i32 = -1;

#[cfg(windows)]
fn load_blas_library(path: &Path) -> Result<Library, libloading::Error> {
    unsafe {
        WindowsLibrary::load_with_flags(
            path,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    }
    .map(Library::from)
}

#[cfg(target_os = "linux")]
fn load_blas_library(path: &Path) -> Result<Library, libloading::Error> {
    unsafe { Library::new(path) }
}

type Gemm = unsafe extern "system" fn(
    Handle,
    i32,
    i32,
    i32,
    i32,
    i32,
    *const c_void,
    *const c_void,
    i32,
    i32,
    *const c_void,
    i32,
    i32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
) -> i32;

pub(super) struct Blas {
    handle: Handle,
    destroy: unsafe extern "system" fn(Handle) -> i32,
    gemm: Gemm,
    _library: Library,
}

impl Blas {
    pub(super) fn load() -> Result<Option<Self>> {
        let path = std::env::var_os("DORY_CUBLAS_LIB");
        #[cfg(windows)]
        let path = path.or_else(|| std::env::var_os("DORY_CUBLAS_DLL"));
        let Some(path) = path else {
            return Ok(None);
        };
        let path = Path::new(&path);
        ensure!(
            path.is_absolute(),
            "the cuBLAS library path must be absolute"
        );
        let library = load_blas_library(path)
            .with_context(|| format!("load cuBLAS at {}", path.display()))?;
        let create = unsafe {
            *library.get::<unsafe extern "system" fn(*mut Handle) -> i32>(b"cublasCreate_v2\0")?
        };
        let destroy = unsafe { *library.get(b"cublasDestroy_v2\0")? };
        let gemm = unsafe { *library.get::<Gemm>(b"cublasGemmEx\0")? };
        let mut handle = null_mut();
        let status = unsafe { create(&mut handle) };
        ensure!(
            status == 0,
            "create cuBLAS handle failed with status {status}"
        );
        Ok(Some(Self {
            handle,
            destroy,
            gemm,
            _library: library,
        }))
    }

    pub(super) fn project(
        &self,
        weights: DevicePtr,
        input: DevicePtr,
        output: DevicePtr,
        rows: u32,
        columns: u32,
        tokens: usize,
    ) -> Result<()> {
        let rows = rows as i32;
        let columns = columns as i32;
        let (alpha, beta) = (1.0f32, 0.0f32);
        // Each row-major token vector is a cuBLAS column. Input columns
        // contain the BF16 high terms followed by the residual terms.
        let status = unsafe {
            (self.gemm)(
                self.handle,
                OP_T,
                OP_N,
                rows,
                (tokens * 2) as i32,
                columns,
                (&raw const alpha).cast(),
                weights as *const c_void,
                BF16,
                columns,
                input as *const c_void,
                BF16,
                columns,
                (&raw const beta).cast(),
                output as *mut c_void,
                F32,
                rows,
                COMPUTE_F32,
                DEFAULT_GEMM,
            )
        };
        ensure!(
            status == 0,
            "launch BF16 cuBLAS GEMM failed with status {status}"
        );
        Ok(())
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.handle) };
    }
}
