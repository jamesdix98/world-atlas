export class AtlasTerrainDetail {
    constructor(atlas) {
        this.atlas = atlas;

        this.container = new PIXI.Container();
        this.container.eventMode = "none";
        this.container.interactiveChildren = false;

        this.reliefFilter = new PIXI.Filter(undefined, `
            varying vec2 vTextureCoord;

            uniform sampler2D uSampler;
            uniform vec3 uSun;
            uniform float uDaylight;

            void main() {
                vec4 tex = texture2D(
                    uSampler, vTextureCoord
                );

                if (tex.a < 0.001) {
                    gl_FragColor = vec4(0.0);
                    return;
                }

                vec3 data = tex.rgb / tex.a;

                vec2 slopeNormal =
                    data.rg * 2.0 - 1.0;

                float up = sqrt(max(
                    0.0,
                    1.0 - dot(slopeNormal, slopeNormal)
                ));

                vec3 normal = normalize(
                    vec3(slopeNormal, up)
                );

                float facing =
                    dot(normal, uSun) - uSun.z;

                float dark = clamp(
                    -facing * 0.85, 0.0, 0.65
                );

                float light = clamp(
                    facing * 0.16, 0.0, 0.12
                );

                // Gentle ambient relief.
                float ambient = data.b * 0.06;

                // Cool moonlight from the northwest.
                vec3 moon = normalize(
                    vec3(-0.65, -0.35, 0.67)
                );

                float moonFacing =
                    dot(normal, moon) - moon.z;

                // Nighttime directional shadows.
                float moonDark = clamp(
                    -moonFacing * 0.55,
                    0.0,
                    0.40
                );

                // Restrained moonlit highlights.
                float moonLight = clamp(
                    moonFacing * 0.26,
                    0.0,
                    0.16
                );

                vec3 dayColor = facing < 0.0
                    ? vec3(0.16, 0.12, 0.13)
                    : vec3(0.82, 0.66, 0.45);

                vec3 nightColor = moonFacing < 0.0
                    ? vec3(0.07, 0.09, 0.16)
                    : vec3(0.46, 0.53, 0.68);

                float dayOpacity = max(dark, light);

                float nightOpacity =
                    max(moonDark, moonLight);

                // Smoothly blend the two lighting conditions.
                float opacity = mix(
                    nightOpacity,
                    dayOpacity,
                    uDaylight
                ) + ambient;

                vec3 color = mix(
                    nightColor * nightOpacity,
                    dayColor * dayOpacity,
                    uDaylight
                );

                color += vec3(0.12, 0.12, 0.16) * ambient;

                gl_FragColor = vec4(
                    color * tex.a,
                    opacity * tex.a
                );
            }
        `, {
            uSun: new Float32Array([0, 0, 1]),
            uDaylight: 1.0
        });

        this.chunks = new Map();
        this.pending = [];
        this.frame = null;
        this.ringCache = new WeakMap();
    }

    setSun(sunNormX, viewNormX) {
        const phase =
            (sunNormX - viewNormX) *
            Math.PI * 2;

        const x = Math.sin(phase);
        const y = 0.18;
        const z = Math.max(0, Math.cos(phase));

        const length = Math.hypot(x, y, z);

        const t = Math.max(
            0,
            Math.min(
                1,
                (Math.cos(phase) + 0.45) / 0.75
            )
        );

        const uniforms =
            this.reliefFilter.uniforms;

        uniforms.uSun[0] = x / length;
        uniforms.uSun[1] = y / length;
        uniforms.uSun[2] = z / length;

        uniforms.uDaylight =
            t * t * (3 - 2 * t);
    }

    clear() {
        if (this.frame !== null) {
            cancelAnimationFrame(this.frame);
        }

        this.frame = null;
        this.pending = [];

        for (const g of this.chunks.values()) {
            g.destroy({
                texture: true,
                baseTexture: true
            });
        }

        this.chunks.clear();
    }

    destroy() {
        this.clear();

        if (!this.container.destroyed) {
            this.container.destroy({ children: true });
        }
        
        this.reliefFilter?.destroy?.();
    }

    update(bounds, sceneW, sceneH, wrap, vectorBlend = 0) {
        this.container.filters =
            this.atlas.state.showSlope
                ? null
                : [this.reliefFilter];
        
        const grid = canvas.grid.size;
        const screenGrid = grid * bounds.scale;

        const fade = Math.max(
            0,
            Math.min(1, vectorBlend)
        );

        this.container.alpha = fade;

        if (!fade || !this.atlas.vectors ||
            !this.atlas.elevGrid) {

            this.clear();
            return;
        }

        const targetChunkPx = Math.max(
            256,
            (bounds.right - bounds.left) * bounds.scale / 5,
            (bounds.bottom - bounds.top) * bounds.scale / 3
        );

        const chunkCells = Math.max(
            4,
            Math.min(
                32768,
                2 ** Math.ceil(
                    Math.log2(targetChunkPx / screenGrid)
                )
            )
        );

        const nx = Math.ceil(sceneW / (chunkCells * grid));
        const ny = Math.ceil(sceneH / (chunkCells * grid));

        const cw = sceneW / nx;
        const ch = sceneH / ny;

        const signature = [
            sceneW,
            sceneH,
            grid,
            chunkCells,
            this.atlas.state.showSlope ? 1 : 0
        ].join(":");

        if (this.signature !== signature) {
            this.clear();
            this.signature = signature;
        }

        const left = wrap
            ? Math.floor(bounds.left / cw) - 1
            : Math.max(0, Math.floor(bounds.left / cw) - 1);

        const right = wrap
            ? Math.floor(bounds.right / cw) + 1
            : Math.min(nx - 1, Math.floor(bounds.right / cw) + 1);

        const top = Math.max(
            0, Math.floor(bounds.top / ch) - 1
        );

        const bottom = Math.min(
            ny - 1, Math.floor(bounds.bottom / ch) + 1
        );

        if ((right-left+1)*(bottom-top+1) > 64) {
            this.clear();
            return;
        }

        const wanted = new Map();

        for (let y = top; y <= bottom; y++) {
            for (let x = left; x <= right; x++) {

                const key = `${x}:${y}`;

                if (!this.chunks.has(key)) {
                    const canonical =
                        ((x % nx) + nx) % nx;

                    wanted.set(key, {
                        key, x, y, canonical,
                        cw, ch, grid, sceneW, sceneH
                    });
                } else {
                    wanted.set(key, null);
                }
            }
        }

        for (const [key, g] of this.chunks) {
            if (!wanted.has(key)) {
                g.destroy({
                    texture: true,
                    baseTexture: true
                });

                this.chunks.delete(key);
            }
        }

        this.pending = [...wanted.values()]
            .filter(Boolean);

        this.pending.sort((a,b) =>
            Math.hypot(
                (a.x+.5)*cw-bounds.cx,
                (a.y+.5)*ch-bounds.cy
            ) -
            Math.hypot(
                (b.x+.5)*cw-bounds.cx,
                (b.y+.5)*ch-bounds.cy
            )
        );

        this.schedule();
    }

    schedule() {
        if (this.frame !== null ||
            !this.pending.length ||
            this.container.destroyed) return;

        this.frame = requestAnimationFrame(() => {
            this.frame = null;

            if (this.container.destroyed) return;

            const item = this.pending.shift();

            if (item && !this.chunks.has(item.key)) {
                this.createChunk(item);
            }

            this.schedule();
        });
    }

    rings(list, l, t, r, b) {
        return (list ?? []).filter(ring => {
            if (!Array.isArray(ring) ||
                ring.length < 3) return false;

            let bb = this.ringCache.get(ring);

            if (!bb) {
                bb = [
                    Infinity, Infinity,
                    -Infinity, -Infinity
                ];

                for (const [x,y] of ring) {
                    bb[0] = Math.min(bb[0], x);
                    bb[1] = Math.min(bb[1], y);
                    bb[2] = Math.max(bb[2], x);
                    bb[3] = Math.max(bb[3], y);
                }

                this.ringCache.set(ring, bb);
            }

            return bb[0] <= r &&
                   bb[2] >= l &&
                   bb[1] <= b &&
                   bb[3] >= t;
        });
    }

    contains(rings, x, y) {
        return rings.some(ring => {
            let inside = false;

            for (
                let i = 0, j = ring.length - 1;
                i < ring.length;
                j = i++
            ) {
                const a = ring[i];
                const b = ring[j];

                if (
                    (a[1] > y) !== (b[1] > y) &&
                    x < (b[0]-a[0]) *
                    (y-a[1]) / (b[1]-a[1]) + a[0]
                ) {
                    inside = !inside;
                }
            }

            return inside;
        });
    }

    classifier(rings, bounds) {
        const [l,t,r,b] = bounds;
        const edgeRings = [];

        for (const ring of rings) {
            let edge = false;

            for (
                let i = 0, j = ring.length - 1;
                i < ring.length;
                j = i++
            ) {
                const a = ring[i];
                const p = ring[j];

                if (
                    Math.max(a[0],p[0]) >= l &&
                    Math.min(a[0],p[0]) <= r &&
                    Math.max(a[1],p[1]) >= t &&
                    Math.min(a[1],p[1]) <= b
                ) {
                    edge = true;
                    break;
                }
            }

            if (edge) {
                edgeRings.push(ring);
            } else if (
                this.contains([ring], (l+r)/2, (t+b)/2)
            ) {
                return () => true;
            }
        }

        return (x,y) => this.contains(edgeRings, x, y);
    }

    terrainHash(x, y) {
        let n =
            Math.imul(x, 374761393) ^
            Math.imul(y, 668265263);

        n = Math.imul(
            n ^ (n >>> 13),
            1274126177
        );

        return ((n ^ (n >>> 16)) >>> 0)
            / 4294967295;
    }

    terrainNoise(x, y, span, worldFeet) {
        const period = Math.max(
            1,
            Math.round(worldFeet / span)
        );

        const frequency = period / worldFeet;

        x *= frequency;
        y *= frequency;

        const ix = Math.floor(x);
        const iy = Math.floor(y);

        let fx = x - ix;
        let fy = y - iy;

        fx = fx * fx * (3 - 2 * fx);
        fy = fy * fy * (3 - 2 * fy);

        const mod = i =>
            ((i % period) + period) % period;

        const a = this.terrainHash(mod(ix), iy);
        const b = this.terrainHash(mod(ix + 1), iy);
        const c = this.terrainHash(mod(ix), iy + 1);
        const d = this.terrainHash(mod(ix + 1), iy + 1);

        const top = a + (b - a) * fx;
        const bottom = c + (d - c) * fx;

        return (top + (bottom - top) * fy) * 2 - 1;
    }

    createChunk(c) {
        const N = 64;
        const P = N + 2;

        const texCanvas = document.createElement("canvas");
        texCanvas.width = N;
        texCanvas.height = N;

        const ctx = texCanvas.getContext("2d");

        const ox = c.canonical * c.cw;
        const oy = c.y * c.ch;

        const feetPerPx = 5 / c.grid;
        const worldFeet = c.sceneW * feetPerPx;

        const dx = c.cw * feetPerPx / N;
        const dy = c.ch * feetPerPx / N;

        const footprint = Math.max(dx, dy);

        const heights = new Float32Array(P * P);

        // Different geographical scales of terrain.
        const bands = [
            { span: 2000, amplitude: 120 },
            { span: 720, amplitude: 55 },
            { span: 260, amplitude: 30 },
            { span: 90, amplitude: 11 },
            { span: 30, amplitude: 4 },
            { span: 10, amplitude: 1.2 }
        ];

        for (let j = 0; j < P; j++) {
            for (let i = 0; i < P; i++) {

            const wx = ox + (i - 0.5) * c.cw / N;
            const wy = oy + (j - 0.5) * c.ch / N;

            const fx = wx * feetPerPx;
            const fy = wy * feetPerPx;

            let h = 0;

            for (const band of bands) {

                // Avoid rendering frequencies too small
                // for the current terrain resolution.
                const weight = Math.max(
                0,
                Math.min(
                    1,
                    (band.span / footprint - 2) / 2
                )
                );

                h += this.terrainNoise(
                fx,
                fy,
                band.span,
                worldFeet
                ) * band.amplitude * weight;
            }

            heights[j * P + i] = h;
            }
        }

        const image = ctx.createImageData(N, N);

        for (let j = 1; j <= N; j++) {
            for (let i = 1; i <= N; i++) {

            const q = j * P + i;

            const sx = (
                heights[q + 1] - heights[q - 1]
            ) / (2 * dx);

            const sy = (
                heights[q + P] - heights[q - P]
            ) / (2 * dy);

            const wx = ox + (i - 0.5) * c.cw / N;
            const wy = oy + (j - 0.5) * c.ch / N;

            const terrain = this.atlas.getTerrainSlopeAt(wx, wy);

            const smooth01 = value => {
                const t = Math.max(0, Math.min(1, value));
                return t * t * (3 - 2 * t);
            };

                        const grade = terrain?.grade ?? 0;

            const steep = smooth01(
                (grade - 8) / 37
            );

            const roughness =
                0.12 + steep * 0.48;

            const k =
                ((j - 1) * N + i - 1) * 4;

            // Retain the survey grade colours.
            if (this.atlas.state.showSlope) {
                let color;

                if (!terrain) {
                    color = [116, 116, 124];
                } else if (grade < 5) {
                    color = [99, 143, 97];
                } else if (grade < 15) {
                    color = [185, 173, 89];
                } else if (grade < 30) {
                    color = [196, 129, 65];
                } else {
                    color = [160, 75, 72];
                }

                image.data[k] = color[0];
                image.data[k + 1] = color[1];
                image.data[k + 2] = color[2];
                image.data[k + 3] = 125;

                continue;
            }

            // Combine geographical slopes
            // with local procedural relief.
            const gx =
                (terrain?.sx ?? 0) * 1.8 +
                sx * roughness;

            const gy =
                (terrain?.sy ?? 0) * 1.8 +
                sy * roughness;

            const length =
                Math.hypot(gx, gy, 1);

            // Store slope direction instead
            // of permanently baked lighting.
            image.data[k] = Math.round(
                (0.5 - 0.5 * gx / length) * 255
            );

            image.data[k + 1] = Math.round(
                (0.5 - 0.5 * gy / length) * 255
            );

            image.data[k + 2] =
                Math.round(steep * 255);

            image.data[k + 3] = 255;
            }
        }

        ctx.putImageData(image, 0, 0);

        // Restrict the relief to existing land.
        const mask = document.createElement("canvas");
        mask.width = N;
        mask.height = N;

        const m = mask.getContext("2d");

        const bounds = [
            ox / c.sceneW,
            oy / c.sceneH,
            (ox + c.cw) / c.sceneW,
            (oy + c.ch) / c.sceneH
        ];

        const paintRings = list => {
            for (const original of this.rings(
            list,
            ...bounds
            )) {

            const pts =
                this.atlas.smoothVectorRing(original);

            m.beginPath();

            for (let i = 0; i < pts.length; i++) {

                const px =
                (pts[i][0] * c.sceneW - ox)
                / c.cw * N;

                const py =
                (pts[i][1] * c.sceneH - oy)
                / c.ch * N;

                if (i === 0) m.moveTo(px, py);
                else m.lineTo(px, py);
            }

            m.closePath();
            m.fill();
            }
        };

        m.fillStyle = "#ffffff";

        paintRings(this.atlas.vectors.coastlines);

        // Remove rivers and lakes from the land mask.
        m.globalCompositeOperation = "destination-out";

        paintRings(this.atlas.vectors.rivers);
        paintRings(this.atlas.vectors.lakes);

        ctx.globalCompositeOperation = "destination-in";
        ctx.drawImage(mask, 0, 0);

        const texture = PIXI.Texture.from(texCanvas);

        texture.baseTexture.scaleMode =
            PIXI.SCALE_MODES.LINEAR;

        const sprite = new PIXI.Sprite(texture);

        sprite.position.set(
            c.x * c.cw,
            c.y * c.ch
        );

        sprite.width = c.cw;
        sprite.height = c.ch;

        sprite.alpha = 0;

        this.container.addChild(sprite);
        this.chunks.set(c.key, sprite);

        const fadeStart = performance.now();
        const fadeDuration = 400;

        const fadeChunk = now => {
        if (sprite.destroyed || !sprite.parent) return;

        const t = Math.max(
            0,
            Math.min(1, (now - fadeStart) / fadeDuration)
        );

        sprite.alpha = t * t * (3 - 2 * t);

        if (canvas.primary &&
            this.atlas.rootContainer?.parent === canvas.primary) {
            canvas.primary.renderDirty = true;
        }

        if (t < 1) {
            requestAnimationFrame(fadeChunk);
        }
        };

        requestAnimationFrame(fadeChunk);

        if (canvas.primary) {
            canvas.primary.renderDirty = true;
        }
    }
}
