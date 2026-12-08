export class Engine {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        EngineFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_engine_free(ptr, 0);
    }
    /**
     * Keep one real camera frame (colour `rgba` w×h, its metric `depth` dw×dh in scene scale, projection and pose) so that
     * `plane_textures` can paint the flat surfaces with real pixels instead of the fused surfel colours.
     * @param {Uint8Array | number[]} rgba
     * @param {number} w
     * @param {number} h
     * @param {Float32Array | number[]} depth
     * @param {Uint8Array | number[]} labels
     * @param {number} dw
     * @param {number} dh
     * @param {Float32Array | number[]} proj
     * @param {Float32Array | number[]} pose
     */
    add_view(rgba, w, h, depth, labels, dw, dh, proj, pose) {
        const val6 = +w;
        const val7 = +h;
        const val8 = +dw;
        const val9 = +dh;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(depth, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray8ToWasm0(labels, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayF32ToWasm0(proj, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArrayF32ToWasm0(pose, wasm.__wbindgen_malloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 4, 4); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.engine_add_view(this.__wbg_ptr, ptr0, len0, val6, val7, ptr1, len1, ptr2, len2, val8, val9, ptr3, len3, ptr4, len4);
    }
    /**
     * Number of boxes and their class ids.
     * @returns {Uint8Array}
     */
    box_classes() {
        const ret = wasm.engine_box_classes(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * @param {number} i
     * @returns {Float32Array}
     */
    box_quad(i) {
        const ret = wasm.engine_box_quad(this.__wbg_ptr, i);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @param {number} i
     * @returns {Uint8Array}
     */
    box_rgba(i) {
        const ret = wasm.engine_box_rgba(this.__wbg_ptr, i);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * Objects as boxes: groups of same-class, non-structural surfels become grid-aligned boxes; every box gets 5 textured
     * faces (top and 4 sides), painted from the real frames where they saw the face, a darker mean colour elsewhere.
     * Returns the number of faces; read them with `box_quad` / `box_rgba`. Boxes: `box_info`.
     * @param {number} cell
     * @returns {number}
     */
    box_textures(cell) {
        const ret = wasm.engine_box_textures(this.__wbg_ptr, cell);
        return ret >>> 0;
    }
    /**
     * Semantic class of each surfel (255 = unknown).
     * @returns {Uint8Array}
     */
    classes() {
        const ret = wasm.engine_classes(this.__wbg_ptr);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    clear() {
        wasm.engine_clear(this.__wbg_ptr);
    }
    /**
     * Forget the camera frames kept for texturing.
     */
    clear_views() {
        wasm.engine_clear_views(this.__wbg_ptr);
    }
    /**
     * Pointer to count×[r, g, b, a] u8 in WASM memory.
     * @returns {number}
     */
    col_ptr() {
        const ret = wasm.engine_col_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * True when two walls meet at a clear corner (the ceiling is only built then).
     * @returns {boolean}
     */
    corners_clear() {
        const ret = wasm.engine_corners_clear(this.__wbg_ptr);
        return ret !== 0;
    }
    /**
     * @returns {number}
     */
    count() {
        const ret = wasm.engine_count(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Remove points that lie behind a wall / floor / ceiling: every camera is on one side of such a surface, so
     * whatever is on the other side (within the surface's extent) cannot have been seen and is a depth error.
     * Surfaces with windows or doors in them are skipped (the view through them is real).
     * @returns {number}
     */
    cull_hidden() {
        const ret = wasm.engine_cull_hidden(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * Flatten walls, floor and ceiling in place: points that form several thin sheets are moved onto one
     * plane per surface. `reach` (metres) is how far from a plane's centre a point is still pulled in.
     * Returns [directions, surfaces, snapped points, points].
     * @param {number} reach
     * @param {number} ux
     * @param {number} uy
     * @param {number} uz
     * @returns {Uint32Array}
     */
    flatten(reach, ux, uy, uz) {
        const ret = wasm.engine_flatten(this.__wbg_ptr, reach, ux, uy, uz);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Like `integrate_metric`, with a semantic class (ADE20K id, 255 = unknown) for every depth pixel.
     * @param {Uint8Array | number[]} rgba
     * @param {number} cw
     * @param {number} ch
     * @param {Float32Array | number[]} depth
     * @param {Uint8Array | number[]} labels
     * @param {number} dw
     * @param {number} dh
     * @param {Float32Array | number[]} proj
     * @param {Float32Array | number[]} pose
     * @param {number} time
     */
    integrate_labeled(rgba, cw, ch, depth, labels, dw, dh, proj, pose, time) {
        const val6 = +cw;
        const val7 = +ch;
        const val8 = +dw;
        const val9 = +dh;
        const val10 = +time;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3, ptr4, len4;
        try {
            ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(depth, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArray8ToWasm0(labels, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayF32ToWasm0(proj, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
            ptr4 = passArrayF32ToWasm0(pose, wasm.__wbindgen_malloc);
            len4 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr4) { wasm.__wbindgen_free(ptr4, len4 * 4, 4); }
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 1, 1); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.engine_integrate_labeled(this.__wbg_ptr, ptr0, len0, val6, val7, ptr1, len1, ptr2, len2, val8, val9, ptr3, len3, ptr4, len4, val10);
    }
    /**
     * Fuse one frame: colour image, metric depth, projection and camera-to-world pose.
     * @param {Uint8Array | number[]} rgba
     * @param {number} cw
     * @param {number} ch
     * @param {Float32Array | number[]} depth
     * @param {number} dw
     * @param {number} dh
     * @param {Float32Array | number[]} proj
     * @param {Float32Array | number[]} pose
     * @param {number} time
     */
    integrate_metric(rgba, cw, ch, depth, dw, dh, proj, pose, time) {
        const val5 = +cw;
        const val6 = +ch;
        const val7 = +dw;
        const val8 = +dh;
        const val9 = +time;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(depth, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF32ToWasm0(proj, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayF32ToWasm0(pose, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        wasm.engine_integrate_metric(this.__wbg_ptr, ptr0, len0, val5, val6, ptr1, len1, val7, val8, ptr2, len2, ptr3, len3, val9);
    }
    constructor() {
        const ret = wasm.engine_new();
        this.__wbg_ptr = ret;
        EngineFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * count×[nx, ny, nz] f32: surface normal of every surfel ((0,0,0) when unknown).
     * @returns {Float32Array}
     */
    normals() {
        const ret = wasm.engine_normals(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * 4 corners (12 floats) then width and height in texels of plane `i`'s texture.
     * @param {number} i
     * @returns {Float32Array}
     */
    plane_quad(i) {
        const ret = wasm.engine_plane_quad(this.__wbg_ptr, i);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Splats (11 floats each) of the points that lie on no plane.
     * @returns {Float32Array}
     */
    plane_rest() {
        const ret = wasm.engine_plane_rest(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * @param {number} i
     * @returns {Uint8Array}
     */
    plane_rgba(i) {
        const ret = wasm.engine_plane_rgba(this.__wbg_ptr, i);
        var v1 = getArrayU8FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 1, 1);
        return v1;
    }
    /**
     * Textured planes: finds the flat surfaces and renders each into a texture. Returns how many there are;
     * read them with `plane_quad` / `plane_rgba`, and the points that are on no plane with `plane_rest`.
     * @param {number} max_planes
     * @param {number} cell
     * @returns {number}
     */
    plane_textures(max_planes, cell) {
        const ret = wasm.engine_plane_textures(this.__wbg_ptr, max_planes, cell);
        return ret >>> 0;
    }
    /**
     * Pointer to count×[x, y, z, radius] f32 in WASM memory.
     * @returns {number}
     */
    pos_ptr() {
        const ret = wasm.engine_pos_ptr(this.__wbg_ptr);
        return ret >>> 0;
    }
    /**
     * RGBA (w×h) → normalized NCHW float tensor (mw×mh) for the depth network
     * (ImageNet mean/std, bilinear resize).
     * @param {Uint8Array | number[]} rgba
     * @param {number} w
     * @param {number} h
     * @param {number} mw
     * @param {number} mh
     * @returns {Float32Array}
     */
    preprocess(rgba, w, h, mw, mh) {
        const val2 = +w;
        const val3 = +h;
        const val4 = +mw;
        const val5 = +mh;
        const ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.engine_preprocess(this.__wbg_ptr, ptr0, len0, val2, val3, val4, val5);
        var v6 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v6;
    }
    /**
     * Depth of one frame with wall / floor / ceiling pixels moved onto the surfaces found by the last `flatten`
     * (second pass). `labels` are ADE20K classes per depth pixel; unchanged where nothing fits.
     * @param {Float32Array | number[]} depth
     * @param {Uint8Array | number[]} labels
     * @param {number} dw
     * @param {number} dh
     * @param {Float32Array | number[]} proj
     * @param {Float32Array | number[]} pose
     * @returns {Float32Array}
     */
    refine_depth(depth, labels, dw, dh, proj, pose) {
        const val5 = +dw;
        const val6 = +dh;
        let ptr0, len0, ptr1, len1, ptr2, len2, ptr3, len3;
        try {
            ptr0 = passArrayF32ToWasm0(depth, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArray8ToWasm0(labels, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
            ptr2 = passArrayF32ToWasm0(proj, wasm.__wbindgen_malloc);
            len2 = WASM_VECTOR_LEN;
            ptr3 = passArrayF32ToWasm0(pose, wasm.__wbindgen_malloc);
            len3 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr3) { wasm.__wbindgen_free(ptr3, len3 * 4, 4); }
            if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 1, 1); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
            throw e;
        }
        const ret = wasm.engine_refine_depth(this.__wbg_ptr, ptr0, len0, ptr1, len1, val5, val6, ptr2, len2, ptr3, len3);
        var v7 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v7;
    }
    /**
     * Gravity as the flattened surfaces see it (3 floats), empty if there is no level surface yet.
     * @returns {Float32Array}
     */
    refined_up() {
        const ret = wasm.engine_refined_up(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Tune at runtime: base_voxel, levels, max_depth, max_age, max_radius,
     * max_surfels, stride, edge_thresh, carve_margin, weight_cap.
     * @param {string} name
     * @param {number} v
     * @returns {boolean}
     */
    set_param(name, v) {
        const val2 = +v;
        const ptr0 = passStringToWasm0(name, wasm.__wbindgen_malloc, wasm.__wbindgen_realloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.engine_set_param(this.__wbg_ptr, ptr0, len0, val2);
        return ret !== 0;
    }
    /**
     * Splats for the Gaussian view, 11 floats each (x y z radius, nx ny nz, r g b a): flat surfaces
     * (ceiling, floor, walls) are found, flattened and merged into big cells; the rest stays as is.
     * @param {number} max_planes
     * @param {number} cell
     * @returns {Float32Array}
     */
    splats(max_planes, cell) {
        const ret = wasm.engine_splats(this.__wbg_ptr, max_planes, cell);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * How often each surfel was observed.
     * @returns {Float32Array}
     */
    weights() {
        const ret = wasm.engine_weights(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
}
if (Symbol.dispose) Engine.prototype[Symbol.dispose] = Engine.prototype.free;

/**
 * Triangle mesh of one depth map (textured by that frame's camera image).
 */
export class MeshData {
    static __wrap(ptr) {
        const obj = Object.create(MeshData.prototype);
        obj.__wbg_ptr = ptr;
        MeshDataFinalization.register(obj, obj.__wbg_ptr, obj);
        return obj;
    }
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        MeshDataFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_meshdata_free(ptr, 0);
    }
    /**
     * @returns {Uint32Array}
     */
    indices() {
        const ret = wasm.meshdata_indices(this.__wbg_ptr);
        var v1 = getArrayU32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * x, y, z, u, v per vertex.
     * @returns {Float32Array}
     */
    verts() {
        const ret = wasm.meshdata_verts(this.__wbg_ptr);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
}
if (Symbol.dispose) MeshData.prototype[Symbol.dispose] = MeshData.prototype.free;

/**
 * Offline reconstruction of a whole video: add keyframes (image + depth), `solve`, read the poses.
 */
export class Reconstruction {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ReconstructionFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_reconstruction_free(ptr, 0);
    }
    /**
     * Add a keyframe. Features are found in `feat_rgba` (a larger copy of the frame, fw×fh);
     * `depth` (dw×dh, metric) is sampled at their positions. Returns the frame count.
     * @param {Uint8Array | number[]} feat_rgba
     * @param {number} fw
     * @param {number} fh
     * @param {Float32Array | number[]} depth
     * @param {number} dw
     * @param {number} dh
     * @returns {number}
     */
    add_frame(feat_rgba, fw, fh, depth, dw, dh) {
        const val3 = +fw;
        const val4 = +fh;
        const val5 = +dw;
        const val6 = +dh;
        let ptr0, len0, ptr1, len1;
        try {
            ptr0 = passArray8ToWasm0(feat_rgba, wasm.__wbindgen_malloc);
            len0 = WASM_VECTOR_LEN;
            ptr1 = passArrayF32ToWasm0(depth, wasm.__wbindgen_malloc);
            len1 = WASM_VECTOR_LEN;
        } catch (e) {
            if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
            if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 1, 1); }
            throw e;
        }
        const ret = wasm.reconstruction_add_frame(this.__wbg_ptr, ptr0, len0, val3, val4, ptr1, len1, val5, val6);
        return ret >>> 0;
    }
    /**
     * Mean reprojection error of frame `i` in pixels (at 640 px height): lower is more trustworthy.
     * @param {number} i
     * @returns {number}
     */
    error(i) {
        const ret = wasm.reconstruction_error(this.__wbg_ptr, i);
        return ret;
    }
    /**
     * The camera's field of view is not known for a video or a phone: try each candidate (vertical, radians), solve, and keep the
     * one that places the most frames with the smallest reprojection error. Returns the chosen vertical fov (left set).
     * @param {Float64Array | number[]} cands
     * @returns {number}
     */
    estimate_fov(cands) {
        const ptr0 = passArrayF64ToWasm0(cands, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.reconstruction_estimate_fov(this.__wbg_ptr, ptr0, len0);
        return ret;
    }
    /**
     * @returns {string}
     */
    log() {
        let deferred1_0;
        let deferred1_1;
        try {
            const ret = wasm.reconstruction_log(this.__wbg_ptr);
            deferred1_0 = ret[0];
            deferred1_1 = ret[1];
            return getStringFromWasm0(ret[0], ret[1]);
        } finally {
            wasm.__wbindgen_free(deferred1_0, deferred1_1, 1);
        }
    }
    /**
     * @param {number} fov_y
     */
    constructor(fov_y) {
        const ret = wasm.reconstruction_new(fov_y);
        this.__wbg_ptr = ret;
        ReconstructionFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Camera-to-world pose of frame `i` (16 floats, app convention), empty if not registered.
     * @param {number} i
     * @returns {Float32Array}
     */
    pose(i) {
        const ret = wasm.reconstruction_pose(this.__wbg_ptr, i);
        var v1 = getArrayF32FromWasm0(ret[0], ret[1]).slice();
        wasm.__wbindgen_free(ret[0], ret[1] * 4, 4);
        return v1;
    }
    /**
     * Factor that turns frame `i`'s depth map into metres in the solved scene.
     * @param {number} i
     * @returns {number}
     */
    scale(i) {
        const ret = wasm.reconstruction_scale(this.__wbg_ptr, i);
        return ret;
    }
    /**
     * Match, verify, chain and bundle-adjust. Returns how many frames got a pose.
     * @returns {number}
     */
    solve() {
        const ret = wasm.reconstruction_solve(this.__wbg_ptr);
        return ret >>> 0;
    }
}
if (Symbol.dispose) Reconstruction.prototype[Symbol.dispose] = Reconstruction.prototype.free;

/**
 * Keyframe selection by shared features (what SLAM systems do): every candidate frame gets ORB features, and a new keyframe is
 * due when the last keyframe's features are no longer matched well in the candidate. Blurry or plain frames find few features,
 * so they are skipped without any separate blur test.
 */
export class Scanner {
    __destroy_into_raw() {
        const ptr = this.__wbg_ptr;
        this.__wbg_ptr = 0;
        ScannerFinalization.unregister(this);
        return ptr;
    }
    free() {
        const ptr = this.__destroy_into_raw();
        wasm.__wbg_scanner_free(ptr, 0);
    }
    /**
     * Find the features of a frame (w×h rgba); returns its id.
     * @param {Uint8Array | number[]} rgba
     * @param {number} w
     * @param {number} h
     * @returns {number}
     */
    add(rgba, w, h) {
        const val2 = +w;
        const val3 = +h;
        const ptr0 = passArray8ToWasm0(rgba, wasm.__wbindgen_malloc);
        const len0 = WASM_VECTOR_LEN;
        const ret = wasm.scanner_add(this.__wbg_ptr, ptr0, len0, val2, val3);
        return ret >>> 0;
    }
    /**
     * @param {number} i
     * @returns {number}
     */
    count(i) {
        const ret = wasm.scanner_count(this.__wbg_ptr, i);
        return ret >>> 0;
    }
    /**
     * How many features of frame `i` are matched (ratio test + cross-check) in frame `j`.
     * @param {number} i
     * @param {number} j
     * @returns {number}
     */
    matches(i, j) {
        const ret = wasm.scanner_matches(this.__wbg_ptr, i, j);
        return ret >>> 0;
    }
    constructor() {
        const ret = wasm.scanner_new();
        this.__wbg_ptr = ret;
        ScannerFinalization.register(this, this.__wbg_ptr, this);
        return this;
    }
    /**
     * Free the features of a frame that is no longer needed.
     * @param {number} i
     */
    release(i) {
        wasm.scanner_release(this.__wbg_ptr, i);
    }
}
if (Symbol.dispose) Scanner.prototype[Symbol.dispose] = Scanner.prototype.free;

/**
 * @param {Float32Array | number[]} depth
 * @param {number} dw
 * @param {number} dh
 * @param {Float32Array | number[]} proj
 * @param {Float32Array | number[]} pose
 * @param {number} stride
 * @param {number} max_depth
 * @param {number} max_ratio
 * @returns {MeshData}
 */
export function build_mesh(depth, dw, dh, proj, pose, stride, max_depth, max_ratio) {
    const val4 = +dw;
    const val5 = +dh;
    const val6 = +stride;
    const val7 = +max_depth;
    const val8 = +max_ratio;
    let ptr0, len0, ptr1, len1, ptr2, len2;
    try {
        ptr0 = passArrayF32ToWasm0(depth, wasm.__wbindgen_malloc);
        len0 = WASM_VECTOR_LEN;
        ptr1 = passArrayF32ToWasm0(proj, wasm.__wbindgen_malloc);
        len1 = WASM_VECTOR_LEN;
        ptr2 = passArrayF32ToWasm0(pose, wasm.__wbindgen_malloc);
        len2 = WASM_VECTOR_LEN;
    } catch (e) {
        if (ptr2) { wasm.__wbindgen_free(ptr2, len2 * 4, 4); }
        if (ptr1) { wasm.__wbindgen_free(ptr1, len1 * 4, 4); }
        if (ptr0) { wasm.__wbindgen_free(ptr0, len0 * 4, 4); }
        throw e;
    }
    const ret = wasm.build_mesh(ptr0, len0, val4, val5, ptr1, len1, ptr2, len2, val6, val7, val8);
    return MeshData.__wrap(ret);
}
function __wbg_get_imports() {
    const import0 = {
        __proto__: null,
        __wbg___wbindgen_throw_4c88d8bf264fd984: function(arg0, arg1) {
            throw new Error(getStringFromWasm0(arg0, arg1));
        },
        __wbindgen_init_externref_table: function() {
            const table = wasm.__wbindgen_externrefs;
            table.set(0, undefined);
            table.set(1024, undefined);
            table.set(1025, null);
            table.set(1026, true);
            table.set(1027, false);
        },
    };
    return {
        __proto__: null,
        "./birdseye_bg.js": import0,
    };
}

const EngineFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_engine_free(ptr, 1));
const MeshDataFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_meshdata_free(ptr, 1));
const ReconstructionFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_reconstruction_free(ptr, 1));
const ScannerFinalization = (typeof FinalizationRegistry === 'undefined')
    ? { register: () => {}, unregister: () => {} }
    : new FinalizationRegistry(ptr => wasm.__wbg_scanner_free(ptr, 1));

function getArrayF32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getFloat32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU32FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint32ArrayMemory0().subarray(ptr / 4, ptr / 4 + len);
}

function getArrayU8FromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return getUint8ArrayMemory0().subarray(ptr / 1, ptr / 1 + len);
}

let cachedFloat32ArrayMemory0 = null;
function getFloat32ArrayMemory0() {
    if (cachedFloat32ArrayMemory0 === null || cachedFloat32ArrayMemory0.byteLength === 0) {
        cachedFloat32ArrayMemory0 = new Float32Array(wasm.memory.buffer);
    }
    return cachedFloat32ArrayMemory0;
}

let cachedFloat64ArrayMemory0 = null;
function getFloat64ArrayMemory0() {
    if (cachedFloat64ArrayMemory0 === null || cachedFloat64ArrayMemory0.byteLength === 0) {
        cachedFloat64ArrayMemory0 = new Float64Array(wasm.memory.buffer);
    }
    return cachedFloat64ArrayMemory0;
}

function getStringFromWasm0(ptr, len) {
    ptr = ptr >>> 0;
    return decodeText(getUint8ArrayMemory0().subarray(ptr, ptr + len));
}

let cachedUint32ArrayMemory0 = null;
function getUint32ArrayMemory0() {
    if (cachedUint32ArrayMemory0 === null || cachedUint32ArrayMemory0.byteLength === 0) {
        cachedUint32ArrayMemory0 = new Uint32Array(wasm.memory.buffer);
    }
    return cachedUint32ArrayMemory0;
}

let cachedUint8ArrayMemory0 = null;
function getUint8ArrayMemory0() {
    if (cachedUint8ArrayMemory0 === null || cachedUint8ArrayMemory0.byteLength === 0) {
        cachedUint8ArrayMemory0 = new Uint8Array(wasm.memory.buffer);
    }
    return cachedUint8ArrayMemory0;
}

function passArray8ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 1, 1) >>> 0;
    getUint8ArrayMemory0().set(arg, ptr / 1);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF32ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 4, 4) >>> 0;
    getFloat32ArrayMemory0().set(arg, ptr / 4);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passArrayF64ToWasm0(arg, malloc) {
    const ptr = malloc(arg.length * 8, 8) >>> 0;
    getFloat64ArrayMemory0().set(arg, ptr / 8);
    WASM_VECTOR_LEN = arg.length;
    return ptr;
}

function passStringToWasm0(arg, malloc, realloc) {
    if (realloc === undefined) {
        const buf = cachedTextEncoder.encode(arg);
        const ptr = malloc(buf.length, 1) >>> 0;
        getUint8ArrayMemory0().subarray(ptr, ptr + buf.length).set(buf);
        WASM_VECTOR_LEN = buf.length;
        return ptr;
    }

    let len = arg.length;
    let ptr = malloc(len, 1) >>> 0;

    const mem = getUint8ArrayMemory0();

    let offset = 0;

    for (; offset < len; offset++) {
        const code = arg.charCodeAt(offset);
        if (code > 0x7F) break;
        mem[ptr + offset] = code;
    }
    if (offset !== len) {
        if (offset !== 0) {
            arg = arg.slice(offset);
        }
        ptr = realloc(ptr, len, len = offset + arg.length * 3, 1) >>> 0;
        const view = getUint8ArrayMemory0().subarray(ptr + offset, ptr + len);
        const ret = cachedTextEncoder.encodeInto(arg, view);

        offset += ret.written;
        ptr = realloc(ptr, len, offset, 1) >>> 0;
    }

    WASM_VECTOR_LEN = offset;
    return ptr;
}

let cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
cachedTextDecoder.decode();
const MAX_SAFARI_DECODE_BYTES = 2146435072;
let numBytesDecoded = 0;
function decodeText(bytes) {
    numBytesDecoded += bytes.length;
    if (numBytesDecoded >= MAX_SAFARI_DECODE_BYTES) {
        cachedTextDecoder = new TextDecoder('utf-8', { ignoreBOM: true });
        cachedTextDecoder.decode();
        numBytesDecoded = bytes.length;
    }
    return cachedTextDecoder.decode(bytes);
}

const cachedTextEncoder = new TextEncoder();

if (!('encodeInto' in cachedTextEncoder)) {
    cachedTextEncoder.encodeInto = function (arg, view) {
        const buf = cachedTextEncoder.encode(arg);
        view.set(buf);
        return {
            read: arg.length,
            written: buf.length
        };
    };
}

let WASM_VECTOR_LEN = 0;

let wasmModule, wasmInstance, wasm;
function __wbg_finalize_init(instance, module) {
    wasmInstance = instance;
    wasm = instance.exports;
    wasmModule = module;
    cachedFloat32ArrayMemory0 = null;
    cachedFloat64ArrayMemory0 = null;
    cachedUint32ArrayMemory0 = null;
    cachedUint8ArrayMemory0 = null;
    wasm.__wbindgen_start();
    return wasm;
}

async function __wbg_load(module, imports) {
    if (typeof Response === 'function' && module instanceof Response) {
        if (!module.ok) {
            throw new Error(`failed to fetch Wasm: ${module.status} ${module.statusText} fetching '${module.url}'`);
        }

        if (typeof WebAssembly.instantiateStreaming === 'function') {
            try {
                return await WebAssembly.instantiateStreaming(module, imports);
            } catch (e) {
                const validResponse = expectedResponseType(module.type);

                if (validResponse && module.headers.get('Content-Type') !== 'application/wasm') {
                    console.warn("`WebAssembly.instantiateStreaming` failed because your server does not serve Wasm with `application/wasm` MIME type. Falling back to `WebAssembly.instantiate` which is slower. Original error:\n", e);

                } else { throw e; }
            }
        }

        const bytes = await module.arrayBuffer();
        return await WebAssembly.instantiate(bytes, imports);
    } else {
        const instance = await WebAssembly.instantiate(module, imports);

        if (instance instanceof WebAssembly.Instance) {
            return { instance, module };
        } else {
            return instance;
        }
    }

    function expectedResponseType(type) {
        switch (type) {
            case 'basic': case 'cors': case 'default': return true;
        }
        return false;
    }
}

function initSync(module) {
    if (wasm !== undefined) return wasm;


    if (module !== undefined) {
        if (Object.getPrototypeOf(module) === Object.prototype) {
            ({module} = module)
        } else {
            console.warn('using deprecated parameters for `initSync()`; pass a single object instead')
        }
    }

    const imports = __wbg_get_imports();
    if (!(module instanceof WebAssembly.Module)) {
        module = new WebAssembly.Module(module);
    }
    const instance = new WebAssembly.Instance(module, imports);
    return __wbg_finalize_init(instance, module);
}

let __wbg_init_promise;
async function __wbg_init(module_or_path) {
    if (wasm !== undefined) return wasm;
    if (__wbg_init_promise === undefined) {
        __wbg_init_promise = __wbg_init_once(module_or_path);
        __wbg_init_promise.catch(() => { __wbg_init_promise = undefined; });
    }
    return __wbg_init_promise;
}

async function __wbg_init_once(module_or_path) {

    if (module_or_path !== undefined) {
        if (Object.getPrototypeOf(module_or_path) === Object.prototype) {
            ({module_or_path} = module_or_path)
        } else {
            console.warn('using deprecated parameters for the initialization function; pass a single object instead')
        }
    }

    if (module_or_path === undefined) {
        module_or_path = new URL('birdseye_bg.wasm', import.meta.url);
    }
    const imports = __wbg_get_imports();

    if (typeof module_or_path === 'string' || (typeof Request === 'function' && module_or_path instanceof Request) || (typeof URL === 'function' && module_or_path instanceof URL)) {
        module_or_path = fetch(module_or_path);
    }

    const { instance, module } = await __wbg_load(await module_or_path, imports);

    return __wbg_finalize_init(instance, module);
}

export { initSync, __wbg_init as default };
