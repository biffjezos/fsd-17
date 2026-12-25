//! The Render view's triangles on the graphics card (WebGPU, no WebGL). The software rasteriser of `mesh.rs` walks every pixel of every
//! triangle on the CPU; here each picture's grid is uploaded once (vertex buffer: place and colour, index buffer: the cells that join),
//! and a drawing is only the camera numbers, one draw call per kept picture. Rotating and zooming then cost
//! the card's work, not the page's.
//!
//! Same rules as the CPU drawing: perspective-correct colours, the nearest surface wins, a newer picture wins over an older one within
//! half a metre per picture of age difference (the CPU rule is exactly half a metre against whatever wrote the pixel; here it is
//! half a metre per step of age, because a depth test cannot compare against a stored value plus a constant), older pictures darker.
//! The picture goes to a WebGPU canvas (`#fsd-render-gpu`) that sits under the 2D canvas, which keeps the rider's arrow.

use crate::gpu_nn::Gpu;
use crate::mesh::Mesh;
use std::sync::Arc;

const SHADER: &str = r#"
struct U {
  a: vec4<f32>,   // camera position c.x c.y c.z, focal length f
  b: vec4<f32>,   // forward (x, z), right (x, z) on the ground
  c: vec4<f32>,   // sin tilt, cos tilt, cx, cy
  d: vec4<f32>,   // width, height, ground y, shade
  e: vec4<f32>,   // age bias in metres, 1 = write the kind of surface into alpha (for the cleaning network)
};
@group(0) @binding(0) var<uniform> u: U;

struct Proj { clip: vec4<f32>, fwd: f32 };

fn project(p: vec3<f32>) -> Proj {
  let d = vec3<f32>(p.x - u.a.x, p.y - u.d.z - u.a.y, p.z - u.a.z);
  let along = d.x * u.b.x + d.z * u.b.y;
  let right = d.x * u.b.z + d.z * u.b.w;
  let fwd = along * u.c.y - d.y * u.c.x;
  let up = along * u.c.x + d.y * u.c.y;
  let f = u.a.w;
  var o: Proj;
  o.fwd = fwd;
  // x_ndc = (cx + f right / fwd) / w * 2 - 1 and y_ndc = 1 - (cy - f up / fwd) / h * 2, times fwd (so the card divides by it again)
  o.clip = vec4<f32>(
    (2.0 * u.c.z / u.d.x - 1.0) * fwd + 2.0 * f * right / u.d.x,
    (1.0 - 2.0 * u.c.w / u.d.y) * fwd + 2.0 * f * up / u.d.y,
    fwd - 0.5,
    fwd);
  return o;
}

fn unpack(c: u32) -> vec3<f32> {
  return vec3<f32>(f32(c & 255u), f32((c >> 8u) & 255u), f32((c >> 16u) & 255u)) / 255.0;
}

struct MIn { @location(0) p: vec3<f32>, @location(1) col: u32 };
struct MOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) col: vec3<f32>,
  @location(1) fwd: f32,
  @location(2) @interpolate(flat) kind: f32,
};

@vertex fn vs_mesh(i: MIn) -> MOut {
  let q = project(i.p);
  var o: MOut;
  o.pos = q.clip;
  o.col = unpack(i.col) * u.d.w;
  o.fwd = q.fwd;
  o.kind = f32(i.col >> 24u);
  return o;
}

struct FOut { @location(0) color: vec4<f32>, @builtin(frag_depth) depth: f32 };

@fragment fn fs_mesh(i: MOut) -> FOut {
  var o: FOut;
  var a = 1.0;
  if (u.e.y > 0.5) { a = i.kind * 32.0 / 255.0; }
  o.color = vec4<f32>(i.col, a);
  o.depth = clamp((i.fwd + u.e.x) / 256.0, 0.0, 1.0);
  return o;
}

"#;

/// The camera numbers of one drawing (the same as `render::Cam`).
#[derive(Clone, Copy)]
pub struct CamUniform {
    pub c: [f32; 3],
    pub f: f32,
    pub fh: [f32; 2],
    pub rh: [f32; 2],
    pub sin_t: f32,
    pub cos_t: f32,
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
    pub ground_y: f32,
    /// Write the kind of surface (1..4 times 32 / 255) into alpha instead of 1: the cleaning network's extra input.
    pub classes: bool,
}

impl CamUniform {
    fn bytes(&self, shade: f32, bias: f32) -> [u8; 80] {
        let v: [f32; 20] = [
            self.c[0],
            self.c[1],
            self.c[2],
            self.f,
            self.fh[0],
            self.fh[1],
            self.rh[0],
            self.rh[1],
            self.sin_t,
            self.cos_t,
            self.cx,
            self.cy,
            self.w,
            self.h,
            self.ground_y,
            shade,
            bias,
            if self.classes { 1.0 } else { 0.0 },
            0.0,
            0.0,
        ];
        let mut out = [0u8; 80];
        for (i, x) in v.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&x.to_le_bytes());
        }
        out
    }
}

/// One picture's surfaces on the card.
pub struct MeshGpu {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    n_idx: u32,
    uni: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

/// The canvas as a surface, the pipelines and the depth buffer.
pub struct View {
    gpu: Arc<Gpu>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    mesh_pipe: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    depth: Option<(wgpu::TextureView, u32, u32, wgpu::Texture)>,
    /// time of the last submission and where its result goes (milliseconds until the card finished)
    last_gpu_bits: Arc<std::sync::atomic::AtomicU64>,
}

impl MeshGpu {
    /// Triangles in this picture's surface.
    pub fn tris(&self) -> usize {
        self.n_idx as usize / 3
    }
}

impl View {
    pub fn new(gpu: Arc<Gpu>, canvas: web_sys::HtmlCanvasElement) -> Result<Self, String> {
        let surface = gpu
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| format!("the Render view's WebGPU canvas could not be created: {e}"))?;
        let caps = surface.get_capabilities(&gpu.adapter_handle);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .ok_or_else(|| "the canvas offers only sRGB formats".to_string())?;
        let alpha = if caps
            .alpha_modes
            .contains(&wgpu::CompositeAlphaMode::PreMultiplied)
        {
            wgpu::CompositeAlphaMode::PreMultiplied
        } else {
            return Err(
                "the canvas cannot be transparent (premultiplied alpha is not offered)".into(),
            );
        };
        let mut config = surface
            .get_default_config(&gpu.adapter_handle, 16, 16)
            .ok_or_else(|| "the canvas has no default configuration".to_string())?;
        config.format = format;
        config.alpha_mode = alpha;
        config.usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let dev = &gpu.device;
        let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("render view"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("render view"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let mesh_attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Uint32];
        let make = |label: &str,
                    vs: &str,
                    fs: &str,
                    buf: wgpu::VertexBufferLayout<'_>|
         -> wgpu::RenderPipeline {
            dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    compilation_options: Default::default(),
                    buffers: &[Some(buf)],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::LessEqual),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let mesh_pipe = make(
            "surfaces",
            "vs_mesh",
            "fs_mesh",
            wgpu::VertexBufferLayout {
                array_stride: 16,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &mesh_attrs,
            },
        );
        Ok(Self {
            gpu,
            surface,
            config,
            mesh_pipe,
            layout,
            depth: None,
            last_gpu_bits: Default::default(),
        })
    }

    fn uniform(&self, label: &str) -> (wgpu::Buffer, wgpu::BindGroup) {
        let uni = self.gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 80,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uni.as_entire_binding(),
                }],
            });
        (uni, bind)
    }

    /// Milliseconds from the last submission until the card said it was done (0 before the first).
    pub fn last_gpu_ms(&self) -> f64 {
        f64::from_bits(
            self.last_gpu_bits
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Uploads one picture's surfaces: a vertex for every grid sample and the indices of the cells that join (two triangles each).
    pub fn upload(&self, m: &Mesh) -> Option<MeshGpu> {
        if m.nx < 2 || m.ny < 2 {
            return None;
        }
        let mut verts = Vec::with_capacity(m.v.len() * 16);
        for v in &m.v {
            for x in v.p {
                verts.extend_from_slice(&x.to_le_bytes());
            }
            let c = v.col[0] as u32
                | (v.col[1] as u32) << 8
                | (v.col[2] as u32) << 16
                | (v.g.min(3) as u32 + 1) << 24;
            verts.extend_from_slice(&c.to_le_bytes());
        }
        let mut idx: Vec<u32> = Vec::new();
        for j in 0..m.ny - 1 {
            for i in 0..m.nx - 1 {
                if !m.cell_ok(i, j) {
                    continue;
                }
                let at = |a: usize, b: usize| (b * m.nx + a) as u32;
                let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
                idx.extend_from_slice(&[a, b, c, b, d, c]);
            }
        }
        if idx.is_empty() {
            return None;
        }
        let dev = &self.gpu.device;
        let vb = wgpu::util::DeviceExt::create_buffer_init(
            dev,
            &wgpu::util::BufferInitDescriptor {
                label: Some("surface vertices"),
                contents: &verts,
                usage: wgpu::BufferUsages::VERTEX,
            },
        );
        let ib = wgpu::util::DeviceExt::create_buffer_init(
            dev,
            &wgpu::util::BufferInitDescriptor {
                label: Some("surface indices"),
                contents: &idx
                    .iter()
                    .flat_map(|i| i.to_le_bytes())
                    .collect::<Vec<u8>>(),
                usage: wgpu::BufferUsages::INDEX,
            },
        );
        let (uni, bind) = self.uniform("picture camera");
        Some(MeshGpu {
            vb,
            ib,
            n_idx: idx.len() as u32,
            uni,
            bind,
        })
    }

    fn ensure_depth(&mut self, w: u32, h: u32) {
        if self.depth.as_ref().is_none_or(|d| d.1 != w || d.2 != h) {
            let tex = self.gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("render depth"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Depth32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            self.depth = Some((tex.create_view(&Default::default()), w, h, tex));
        }
    }

    /// Writes the camera numbers and records the render pass into `target`; returns the number of triangles.
    fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        cam: &CamUniform,
        pics: &[(&MeshGpu, f32, f32)],
        keep_depth: bool,
    ) -> usize {
        let q = &self.gpu.queue;
        let mut tris = 0usize;
        for (m, shade, bias) in pics {
            q.write_buffer(&m.uni, 0, &cam.bytes(*shade, *bias));
            tris += m.n_idx as usize / 3;
        }
        let depth_view = &self.depth.as_ref().expect("depth").0;
        let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("render view"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: if keep_depth {
                        wgpu::StoreOp::Store
                    } else {
                        wgpu::StoreOp::Discard
                    },
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        rp.set_pipeline(&self.mesh_pipe);
        for (m, _, _) in pics {
            rp.set_bind_group(0, &m.bind, &[]);
            rp.set_vertex_buffer(0, m.vb.slice(..));
            rp.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
            rp.draw_indexed(0..m.n_idx, 0, 0..1);
        }
        drop(rp);
        tris
    }

    /// Draws the pictures, oldest first (`pics`: surfaces, shade, age bias in metres), to the canvas. Returns
    /// the number of triangles. The card's finishing time is written to `last_gpu_ms` when the work is done.
    pub fn draw(
        &mut self,
        cam: &CamUniform,
        pics: &[(&MeshGpu, f32, f32)],
    ) -> Result<usize, String> {
        let (w, h) = (cam.w as u32, cam.h as u32);
        if w == 0 || h == 0 {
            return Ok(0);
        }
        if self.config.width != w || self.config.height != h {
            self.config.width = w;
            self.config.height = h;
            self.surface.configure(&self.gpu.device, &self.config);
        }
        self.ensure_depth(w, h);
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t)
            | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            other => {
                return Err(format!(
                    "the Render view's canvas gave no picture to draw on ({})",
                    match other {
                        wgpu::CurrentSurfaceTexture::Timeout => "timeout",
                        wgpu::CurrentSurfaceTexture::Occluded => "occluded",
                        wgpu::CurrentSurfaceTexture::Outdated => "outdated",
                        wgpu::CurrentSurfaceTexture::Lost => "lost",
                        _ => "validation error",
                    }
                ))
            }
        };
        let view = frame.texture.create_view(&Default::default());
        let mut enc = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("render view"),
            });
        let tris = self.encode(&mut enc, &view, cam, pics, false);
        let t0 = crate::now();
        let q = &self.gpu.queue;
        q.submit([enc.finish()]);
        let slot = self.last_gpu_bits.clone();
        q.on_submitted_work_done(move || {
            slot.store(
                (crate::now() - t0).to_bits(),
                std::sync::atomic::Ordering::Relaxed,
            )
        });
        q.present(frame);
        Ok(tris)
    }

    /// The same drawing into a texture that is copied to a buffer (the test reads the pixels back: a headless browser does not show
    /// WebGPU canvases). Returns the buffer to read with `Readback::read`.
    pub fn draw_offscreen(
        &mut self,
        cam: &CamUniform,
        pics: &[(&MeshGpu, f32, f32)],
    ) -> Result<Readback, String> {
        self.draw_offscreen_inner(cam, pics, false).map(|r| r.0)
    }

    /// The same, and the depth buffer too (view distance of each pixel in metres, including the age bias of the
    /// pictures: 0.5 m per picture of age), for the cleaning network's gap fill on the page.
    pub fn draw_offscreen_with_depth(
        &mut self,
        cam: &CamUniform,
        pics: &[(&MeshGpu, f32, f32)],
    ) -> Result<(Readback, DepthReadback), String> {
        let (c, d) = self.draw_offscreen_inner(cam, pics, true)?;
        Ok((c, d.expect("depth read")))
    }

    fn draw_offscreen_inner(
        &mut self,
        cam: &CamUniform,
        pics: &[(&MeshGpu, f32, f32)],
        with_depth: bool,
    ) -> Result<(Readback, Option<DepthReadback>), String> {
        let (w, h) = (cam.w as u32, cam.h as u32);
        self.ensure_depth(w, h);
        let dev = &self.gpu.device;
        let tex = dev.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen render"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.config.format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let bpr = (w * 4).div_ceil(256) * 256;
        let buf = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("offscreen read"),
            size: (bpr * h) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("offscreen"),
        });
        self.encode(&mut enc, &view, cam, pics, with_depth);
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bpr),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        let depth = if with_depth {
            let dbuf = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("offscreen depth read"),
                size: (bpr * h) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let dtex = &self.depth.as_ref().expect("depth").3;
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: dtex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::DepthOnly,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &dbuf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(bpr),
                        rows_per_image: Some(h),
                    },
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            Some(DepthReadback {
                gpu: self.gpu.clone(),
                buf: dbuf,
                w,
                h,
                bpr,
            })
        } else {
            None
        };
        self.gpu.queue.submit([enc.finish()]);
        Ok((
            Readback {
                gpu: self.gpu.clone(),
                buf,
                w,
                h,
                bpr,
                bgra: matches!(self.config.format, wgpu::TextureFormat::Bgra8Unorm),
            },
            depth,
        ))
    }
}

/// An offscreen drawing waiting to be read.
pub struct Readback {
    gpu: Arc<Gpu>,
    buf: wgpu::Buffer,
    w: u32,
    h: u32,
    bpr: u32,
    bgra: bool,
}

impl Readback {
    /// RGBA bytes, w x h x 4 (alpha 0 where nothing was drawn).
    pub async fn read(self) -> Result<Vec<u8>, String> {
        let sig = crate::gpu_train::Signal::default();
        let s2 = sig.clone();
        self.buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            s2.fire(r.map_err(|e| format!("{e:?}")))
        });
        sig.await.map_err(|e| self.gpu.explain(e))?;
        let mut out = Vec::with_capacity((self.w * self.h * 4) as usize);
        {
            let m = self
                .buf
                .slice(..)
                .get_mapped_range()
                .map_err(|e| self.gpu.explain(format!("{e:?}")))?;
            for y in 0..self.h as usize {
                let row = &m[y * self.bpr as usize..y * self.bpr as usize + self.w as usize * 4];
                if self.bgra {
                    out.extend(
                        row.as_chunks::<4>()
                            .0
                            .iter()
                            .flat_map(|p| [p[2], p[1], p[0], p[3]]),
                    );
                } else {
                    out.extend_from_slice(row);
                }
            }
        }
        self.buf.unmap();
        Ok(out)
    }
}

/// The depth buffer of an offscreen drawing waiting to be read.
pub struct DepthReadback {
    gpu: Arc<Gpu>,
    buf: wgpu::Buffer,
    w: u32,
    h: u32,
    bpr: u32,
}

impl DepthReadback {
    /// View distance in metres of every pixel (w x h; 256 where nothing was drawn: the buffer is cleared to 1.0).
    pub async fn read(self) -> Result<Vec<f32>, String> {
        let sig = crate::gpu_train::Signal::default();
        let s2 = sig.clone();
        self.buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            s2.fire(r.map_err(|e| format!("{e:?}")))
        });
        sig.await.map_err(|e| self.gpu.explain(e))?;
        let mut out = Vec::with_capacity((self.w * self.h) as usize);
        {
            let m = self
                .buf
                .slice(..)
                .get_mapped_range()
                .map_err(|e| self.gpu.explain(format!("{e:?}")))?;
            for y in 0..self.h as usize {
                let row = &m[y * self.bpr as usize..y * self.bpr as usize + self.w as usize * 4];
                out.extend(
                    row.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * 256.0),
                );
            }
        }
        self.buf.unmap();
        Ok(out)
    }
}
