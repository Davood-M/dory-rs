use super::{ContextHandle, DevicePtr, Handle, check};
use anyhow::{Context, Result, ensure};
use libloading::os::windows::Library;
use std::{ptr::null_mut, rc::Rc};

const STREAM_NON_BLOCKING: u32 = 1;
const CAPTURE_THREAD_LOCAL: i32 = 1;

pub(super) struct GraphDriver {
    stream_create: unsafe extern "system" fn(*mut Handle, u32) -> i32,
    stream_destroy: unsafe extern "system" fn(Handle) -> i32,
    capture_begin: unsafe extern "system" fn(Handle, i32) -> i32,
    capture_end: unsafe extern "system" fn(Handle, *mut Handle) -> i32,
    copy_async: unsafe extern "system" fn(DevicePtr, DevicePtr, usize, Handle) -> i32,
    graph_destroy: unsafe extern "system" fn(Handle) -> i32,
    graph_instantiate: unsafe extern "system" fn(*mut Handle, Handle, u64) -> i32,
    exec_destroy: unsafe extern "system" fn(Handle) -> i32,
    graph_launch: unsafe extern "system" fn(Handle, Handle) -> i32,
}

impl GraphDriver {
    pub(super) fn load(library: &Library) -> Result<Self> {
        Ok(unsafe {
            Self {
                stream_create: *library.get(b"cuStreamCreate\0")?,
                stream_destroy: *library.get(b"cuStreamDestroy_v2\0")?,
                capture_begin: *library.get(b"cuStreamBeginCapture_v2\0")?,
                capture_end: *library.get(b"cuStreamEndCapture\0")?,
                copy_async: *library.get(b"cuMemcpyDtoDAsync_v2\0")?,
                graph_destroy: *library.get(b"cuGraphDestroy\0")?,
                graph_instantiate: *library.get(b"cuGraphInstantiateWithFlags\0")?,
                exec_destroy: *library.get(b"cuGraphExecDestroy\0")?,
                graph_launch: *library.get(b"cuGraphLaunch\0")?,
            }
        })
    }

    pub(super) fn copy(
        &self,
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
        stream: Handle,
    ) -> Result<()> {
        check(
            unsafe { (self.copy_async)(dst, src, bytes, stream) },
            "capture CUDA device copy",
        )
    }
}

struct CaptureStream<'a> {
    context: &'a ContextHandle,
    api: &'a GraphDriver,
    handle: Handle,
}

impl<'a> CaptureStream<'a> {
    fn begin(context: &'a ContextHandle, api: &'a GraphDriver) -> Result<Self> {
        ensure!(
            context.capture_stream.get().is_null(),
            "a CUDA graph capture is already active"
        );
        let mut stream = Self {
            context,
            api,
            handle: null_mut(),
        };
        check(
            unsafe { (api.stream_create)(&mut stream.handle, STREAM_NON_BLOCKING) },
            "create CUDA capture stream",
        )?;
        check(
            unsafe { (api.capture_begin)(stream.handle, CAPTURE_THREAD_LOCAL) },
            "begin CUDA graph capture",
        )?;
        context.capture_stream.set(stream.handle);
        Ok(stream)
    }

    fn finish(&self) -> (i32, CapturedGraph<'a>) {
        let mut graph = CapturedGraph {
            api: self.api,
            handle: null_mut(),
        };
        let code = unsafe { (self.api.capture_end)(self.handle, &mut graph.handle) };
        self.context.capture_stream.set(null_mut());
        (code, graph)
    }
}

impl Drop for CaptureStream<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if self.context.capture_stream.get() == self.handle {
                // A failed recording still needs to exit capture mode.
                drop(self.finish());
            }
            unsafe { (self.api.stream_destroy)(self.handle) };
        }
    }
}

struct CapturedGraph<'a> {
    api: &'a GraphDriver,
    handle: Handle,
}

impl Drop for CapturedGraph<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.api.graph_destroy)(self.handle) };
        }
    }
}

pub(crate) struct GraphExec {
    context: Rc<ContextHandle>,
    handle: Handle,
}

impl GraphExec {
    pub(super) fn capture(
        context: &Rc<ContextHandle>,
        record: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        let api = context
            .driver
            .graphs
            .as_ref()
            .context("CUDA Graph support is unavailable")?;
        let stream = CaptureStream::begin(context, api)?;
        record()?;
        let (code, graph) = stream.finish();
        check(code, "end CUDA graph capture")?;
        let mut exec = Self {
            context: Rc::clone(context),
            handle: null_mut(),
        };
        check(
            unsafe { (api.graph_instantiate)(&mut exec.handle, graph.handle, 0) },
            "instantiate CUDA graph",
        )?;
        Ok(exec)
    }

    pub(crate) fn launch(&self) -> Result<()> {
        let api = self
            .context
            .driver
            .graphs
            .as_ref()
            .expect("instantiated graph");
        ensure!(
            self.context.capture_stream.get().is_null(),
            "cannot replay CUDA graph during capture"
        );
        // Replay on the legacy default stream so the input uploads, replay, and
        // logits download are ordered without extra synchronization.
        check(
            unsafe { (api.graph_launch)(self.handle, null_mut()) },
            "replay CUDA decode graph",
        )?;
        if !self.context.graph_replayed.replace(true) {
            eprintln!("CUDA Graph replay enabled for decode");
        }
        Ok(())
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let api = self
                .context
                .driver
                .graphs
                .as_ref()
                .expect("instantiated graph");
            unsafe { (api.exec_destroy)(self.handle) };
        }
    }
}
