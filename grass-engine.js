/**
 * Grass Engine — Shared WebGPU grass field renderer
 * Each page imports this and configures its own camera path & environment.
 */
import * as THREE from 'three/webgpu';
import {
	Fn, uniform, float, vec3, instancedArray, instanceIndex, uv,
	positionGeometry, positionWorld, sin, cos, pow, smoothstep, mix,
	sqrt, select, hash, time, deltaTime, PI, mx_noise_float,
	pass, mrt, output, transformedNormalView,
} from 'three/tsl';
import { dof } from 'three/examples/jsm/tsl/display/DepthOfFieldNode.js';

export async function initGrassEngine(config = {}) {
	const BLADE_COUNT = config.bladeCount || 120000;
	const FIELD_SIZE = config.fieldSize || 30;

	// ─── Scene ────────────────────────────────────────────────────────
	const scene = new THREE.Scene();

	const skyColors = config.skyColors || {
		top: '#000000', midHigh: '#000000', midLow: '#000000', horizon: '#000000',
	};

	function buildSkyTexture() {
		const w = 2, h = 512;
		const canvas = document.createElement('canvas');
		canvas.width = w; canvas.height = h;
		const ctx = canvas.getContext('2d');
		const grad = ctx.createLinearGradient(0, 0, 0, h);
		grad.addColorStop(0.0, skyColors.top);
		grad.addColorStop(0.35, skyColors.midHigh);
		grad.addColorStop(0.65, skyColors.midLow);
		grad.addColorStop(1.0, skyColors.horizon);
		ctx.fillStyle = grad;
		ctx.fillRect(0, 0, w, h);
		const tex = new THREE.CanvasTexture(canvas);
		tex.mapping = THREE.EquirectangularReflectionMapping;
		tex.colorSpace = THREE.SRGBColorSpace;
		return tex;
	}

	scene.background = buildSkyTexture();
	scene.fog = new THREE.FogExp2('#000000', 0.035);

	const camera = new THREE.PerspectiveCamera(38, innerWidth / innerHeight, 0.1, 100);
	const startPos = config.cameraStart || [0, 8, 18];
	camera.position.set(startPos[0], startPos[1], startPos[2]);
	camera.lookAt(0, 0, 0);

	const renderer = new THREE.WebGPURenderer({ antialias: true });
	const isMobile = window.innerWidth < 768;
	const maxDPR = window.innerWidth < 1200 ? 1.5 : Math.min(devicePixelRatio, 2);
	renderer.setPixelRatio(maxDPR);
	renderer.setSize(innerWidth, innerHeight);
	renderer.toneMapping = THREE.ACESFilmicToneMapping;
	renderer.toneMappingExposure = 1.0;
	document.body.appendChild(renderer.domElement);
	await renderer.init();

	// ─── GPU Buffers ──────────────────────────────────────────────────
	const bladeData = instancedArray(BLADE_COUNT, 'vec4');
	const bendState = instancedArray(BLADE_COUNT, 'vec4');
	const bladeBound = instancedArray(BLADE_COUNT, 'float');

	// ─── Uniforms ─────────────────────────────────────────────────────
	const mouseWorld = uniform(new THREE.Vector3(99999, 0, 99999));
	const mouseRadius = uniform(6.1);
	const mouseStrength = uniform(4.0);
	const outerRadius = uniform(9.4);
	const outerStrength = uniform(1.45);
	const camSphereWorld = uniform(new THREE.Vector3(99999, 0, 99999));
	const camSphereRadius = uniform(15.0);
	const camSphereStrength = uniform(5.9);
	const grassDensity = uniform(1.0);
	const windSpeed = uniform(1.3);
	const windAmplitude = uniform(0.21);
	const bladeWidth = uniform(4.0);
	const bladeTipWidth = uniform(0.19);
	const bladeHeight = uniform(1.6);
	const bladeHeightVariation = uniform(0.5);
	const bladeLean = uniform(1.1);
	const noiseAmplitude = uniform(1.85);
	const noiseFrequency = uniform(0.3);
	const noise2Amplitude = uniform(0.2);
	const noise2Frequency = uniform(15);
	const bladeColorVariation = uniform(0.93);
	const groundRadius = uniform(13.8);
	const groundFalloff = uniform(2.4);
	const bladeBaseColor = uniform(new THREE.Color('#0e1e04'));
	const bladeTipColor = uniform(new THREE.Color('#c8b840'));
	const backgroundColor = uniform(new THREE.Color('#000000'));
	const groundColor = uniform(new THREE.Color('#000000'));
	const fogStart = uniform(6.5);
	const fogEnd = uniform(12.0);
	const fogIntensity = uniform(1.0);
	const fogColor = uniform(new THREE.Color('#000000'));
	const goldenTipColor = uniform(new THREE.Color('#d4b838'));
	const greenTipColor = uniform(new THREE.Color('#4a7a14'));
	const midColor = uniform(new THREE.Color('#2d4e0e'));
	const focusDistanceU = uniform(31.83);
	const focalLengthU = uniform(10.0);
	const bokehScaleU = uniform(12.5);
	let dofEnabled = !isMobile;
	let mouseFocusDist = 10.0;
	let autoFocusSmoothed = 10.0;

	const noise2D = Fn(([x, z]) => mx_noise_float(vec3(x, float(0), z)).mul(0.5).add(0.5));

	// ─── Compute Init ──────────────────────────────────────────────
	const computeInit = Fn(() => {
		const blade = bladeData.element(instanceIndex);
		const col = instanceIndex.mod(283);
		const row = instanceIndex.div(283);
		const jx = hash(instanceIndex).sub(0.5);
		const jz = hash(instanceIndex.add(7919)).sub(0.5);
		const wx = col.toFloat().add(jx).div(float(283)).sub(0.5).mul(FIELD_SIZE);
		const wz = row.toFloat().add(jz).div(float(283)).sub(0.5).mul(FIELD_SIZE);
		blade.x.assign(wx);
		blade.y.assign(wz);
		blade.z.assign(hash(instanceIndex.add(1337)).mul(PI.mul(2)));
		const n1 = noise2D(wx.mul(noiseFrequency), wz.mul(noiseFrequency));
		const n2 = noise2D(wx.mul(noiseFrequency.mul(noise2Frequency)).add(50), wz.mul(noiseFrequency.mul(noise2Frequency)).add(50));
		const clump = n1.mul(noiseAmplitude).sub(noise2Amplitude).add(n2.mul(noise2Amplitude).mul(2)).max(0);
		blade.w.assign(clump);
		const dist = sqrt(wx.mul(wx).add(wz.mul(wz)));
		const edgeNoise = noise2D(wx.mul(0.25).add(100), wz.mul(0.25).add(100));
		const maxR = float(12.0).add(edgeNoise.sub(0.5).mul(6.0));
		const boundary = float(1).sub(smoothstep(maxR.sub(1.5), maxR, dist));
		bladeBound.element(instanceIndex).assign(select(boundary.lessThan(0.05), float(0), boundary));
	})().compute(BLADE_COUNT);

	// ─── Compute Update ────────────────────────────────────────────
	const computeUpdate = Fn(() => {
		const blade = bladeData.element(instanceIndex);
		const bend = bendState.element(instanceIndex);
		const bx = blade.x, bz = blade.y;
		const w1 = sin(bx.mul(0.35).add(bz.mul(0.12)).add(time.mul(windSpeed)));
		const w2 = sin(bx.mul(0.18).add(bz.mul(0.28)).add(time.mul(windSpeed.mul(0.67))).add(1.7));
		const windX = w1.add(w2).mul(windAmplitude);
		const windZ = w1.sub(w2).mul(windAmplitude.mul(0.55));
		const lw = deltaTime.mul(4.0).saturate();
		bend.x.assign(mix(bend.x, windX, lw));
		bend.y.assign(mix(bend.y, windZ, lw));
		const dx = bx.sub(mouseWorld.x), dz = bz.sub(mouseWorld.z);
		const dist = sqrt(dx.mul(dx).add(dz.mul(dz))).add(0.0001);
		const falloff = float(1).sub(dist.div(mouseRadius).saturate());
		const influence = falloff.mul(falloff).mul(mouseStrength);
		const pushX = dx.div(dist).mul(influence), pushZ = dz.div(dist).mul(influence);
		const odx = bx.sub(mouseWorld.x), odz = bz.sub(mouseWorld.z);
		const odist = sqrt(odx.mul(odx).add(odz.mul(odz))).add(0.0001);
		const ofalloff = float(1).sub(odist.div(outerRadius).saturate());
		const oinfluence = ofalloff.mul(ofalloff).mul(outerStrength);
		const opushX = odx.div(odist).mul(oinfluence), opushZ = odz.div(odist).mul(oinfluence);
		const cdx = bx.sub(camSphereWorld.x), cdz = bz.sub(camSphereWorld.z);
		const cdist = sqrt(cdx.mul(cdx).add(cdz.mul(cdz))).add(0.0001);
		const cfalloff = float(1).sub(cdist.div(camSphereRadius).saturate());
		const cinfluence = cfalloff.mul(cfalloff).mul(camSphereStrength);
		const cpushX = cdx.div(cdist).mul(cinfluence), cpushZ = cdz.div(cdist).mul(cinfluence);
		const totalPushX = pushX.add(opushX).add(cpushX);
		const totalPushZ = pushZ.add(opushZ).add(cpushZ);
		const targetMag = sqrt(totalPushX.mul(totalPushX).add(totalPushZ.mul(totalPushZ)));
		const currentMag = sqrt(bend.z.mul(bend.z).add(bend.w.mul(bend.w)));
		const lm = select(targetMag.greaterThan(currentMag), deltaTime.mul(12.0), deltaTime.mul(1)).saturate();
		bend.z.assign(mix(bend.z, totalPushX, lm));
		bend.w.assign(mix(bend.w, totalPushZ, lm));
	})().compute(BLADE_COUNT);

	// ─── Blade Geometry ─────────────────────────────────────────────
	function createBladeGeometry() {
		const segs = 5, W = 0.055, H = 1.0;
		const verts = [], norms = [], uvArr = [], idx = [];
		for (let i = 0; i <= segs; i++) {
			const t = i / segs, y = t * H, hw = W * 0.5 * (1.0 - t * 0.82);
			verts.push(-hw, y, 0, hw, y, 0);
			norms.push(0, 0, 1, 0, 0, 1);
			uvArr.push(0, t, 1, t);
		}
		for (let i = 0; i < segs; i++) { const b = i * 2; idx.push(b, b + 1, b + 2, b + 1, b + 3, b + 2); }
		const geo = new THREE.BufferGeometry();
		geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
		geo.setAttribute('normal', new THREE.Float32BufferAttribute(norms, 3));
		geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvArr, 2));
		geo.setIndex(idx);
		return geo;
	}

	// ─── Grass Material ─────────────────────────────────────────────
	const grassMat = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, fog: true });

	grassMat.positionNode = Fn(() => {
		const blade = bladeData.element(instanceIndex);
		const bend = bendState.element(instanceIndex);
		const worldX = blade.x, worldZ = blade.y, rotY = blade.z;
		const boundary = bladeBound.element(instanceIndex);
		const visible = select(hash(instanceIndex.add(9999)).lessThan(grassDensity.mul(0.5)), float(1), float(0));
		const hVar = hash(instanceIndex.add(5555)).mul(bladeHeightVariation);
		const heightScale = float(0.35).add(blade.w).add(hVar).mul(boundary).mul(visible);
		const taper = float(1).sub(uv().y.mul(float(1).sub(bladeTipWidth)));
		const lx = positionGeometry.x.mul(bladeWidth).mul(taper).mul(heightScale.sign());
		const ly = positionGeometry.y.mul(heightScale).mul(bladeHeight);
		const cY = cos(rotY), sY = sin(rotY);
		const rx = lx.mul(cY), rz = lx.mul(sY);
		const t = uv().y;
		const bendFactor = pow(t, 1.8);
		const staticBendX = hash(instanceIndex.add(7777)).sub(0.5).mul(bladeLean);
		const staticBendZ = hash(instanceIndex.add(8888)).sub(0.5).mul(bladeLean);
		const bendX = staticBendX.add(bend.x).add(bend.z);
		const bendZ = staticBendZ.add(bend.y).add(bend.w);
		const relX = rx.add(bendX.mul(bendFactor).mul(bladeHeight));
		const relY = ly;
		const relZ = rz.add(bendZ.mul(bendFactor).mul(bladeHeight));
		const origLen = sqrt(rx.mul(rx).add(ly.mul(ly)).add(rz.mul(rz)));
		const newLen = sqrt(relX.mul(relX).add(relY.mul(relY)).add(relZ.mul(relZ)));
		const scale = origLen.div(newLen.max(0.0001));
		return vec3(worldX.add(relX.mul(scale)), relY.mul(scale), worldZ.add(relZ.mul(scale)));
	})();

	grassMat.colorNode = Fn(() => {
		const t = uv().y;
		const clump = bladeData.element(instanceIndex).w.saturate();
		const bladeHash = hash(instanceIndex.add(4242));
		const isGolden = bladeHash.lessThan(0.4);
		const lowerGrad = smoothstep(float(0.0), float(0.45), t);
		const upperGrad = smoothstep(float(0.4), float(0.85), t);
		const tipMix = float(1).sub(bladeColorVariation).add(clump.mul(bladeColorVariation));
		const greenTip = mix(greenTipColor, bladeTipColor, tipMix);
		const warmTip = mix(greenTipColor, goldenTipColor, tipMix);
		const tipFinal = mix(greenTip, warmTip, select(isGolden, float(1), float(0)));
		const lowerColor = mix(bladeBaseColor, midColor, lowerGrad);
		const grassColor = mix(lowerColor, tipFinal, upperGrad);
		const blade = bladeData.element(instanceIndex);
		const dist = sqrt(blade.x.mul(blade.x).add(blade.y.mul(blade.y)));
		const fogFactor = smoothstep(fogStart, fogEnd, dist).mul(fogIntensity);
		return mix(grassColor, fogColor, fogFactor);
	})();

	grassMat.opacityNode = Fn(() => {
		const blade = bladeData.element(instanceIndex);
		const dist = sqrt(blade.x.mul(blade.x).add(blade.y.mul(blade.y)));
		const fadeEnd = select(fogIntensity.greaterThan(0.01), fogEnd.add(2.0), float(15.0));
		const fadeFactor = float(1).sub(smoothstep(fadeEnd.sub(5.0), fadeEnd, dist));
		return smoothstep(float(0.0), float(0.1), uv().y).mul(fadeFactor);
	})();
	grassMat.transparent = true;

	// ─── Instances ──────────────────────────────────────────────────
	const bladeGeo = createBladeGeometry();
	const grass = new THREE.InstancedMesh(bladeGeo, grassMat, BLADE_COUNT);
	grass.frustumCulled = false;
	scene.add(grass);
	const dummy = new THREE.Object3D();
	for (let i = 0; i < BLADE_COUNT; i++) grass.setMatrixAt(i, dummy.matrix);
	grass.instanceMatrix.needsUpdate = true;

	// ─── Ground ─────────────────────────────────────────────────────
	const groundMat = new THREE.MeshBasicNodeMaterial();
	groundMat.colorNode = Fn(() => {
		const wx = positionWorld.x, wz = positionWorld.z;
		const dist = sqrt(wx.mul(wx).add(wz.mul(wz)));
		const edgeNoise = noise2D(wx.mul(0.25).add(100), wz.mul(0.25).add(100));
		const maxR = groundRadius.add(edgeNoise.sub(0.5).mul(4.0));
		const t = smoothstep(maxR.sub(groundFalloff), maxR, dist);
		return mix(groundColor, backgroundColor, t);
	})();
	const ground = new THREE.Mesh(new THREE.PlaneGeometry(FIELD_SIZE * 5, FIELD_SIZE * 5), groundMat);
	ground.rotation.x = -Math.PI / 2;
	scene.add(ground);

	// ─── Lighting ───────────────────────────────────────────────────
	scene.add(new THREE.AmbientLight(0xffffff, 0.6));
	const dirLight = new THREE.DirectionalLight(0xfff4e0, 1.5);
	dirLight.position.set(5, 10, 7);
	scene.add(dirLight);

	// ─── Post Processing ─────────────────────────────────────────────
	const postProcessing = new THREE.PostProcessing(renderer);
	const scenePass = pass(scene, camera);
	scenePass.setMRT(mrt({ output: output, normal: transformedNormalView }));
	const sceneColor = scenePass.getTextureNode('output');
	const sceneViewZ = scenePass.getViewZNode();
	const dofOutput = dof(sceneColor, sceneViewZ, focusDistanceU, focalLengthU, bokehScaleU);
	postProcessing.outputNode = dofEnabled ? dofOutput : sceneColor;
	postProcessing.needsUpdate = true;

	function rebuildPipeline() {
		postProcessing.outputNode = dofEnabled ? dofOutput : sceneColor;
		postProcessing.needsUpdate = true;
	}

	// ─── Mouse ──────────────────────────────────────────────────────
	const raycaster = new THREE.Raycaster();
	const mouseNDC = new THREE.Vector2();
	const grassPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
	const hitPoint = new THREE.Vector3();

	window.addEventListener('mousemove', (e) => {
		mouseNDC.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
		raycaster.setFromCamera(mouseNDC, camera);
		if (raycaster.ray.intersectPlane(grassPlane, hitPoint)) {
			mouseWorld.value.copy(hitPoint);
			mouseFocusDist = camera.position.distanceTo(hitPoint);
		}
	});
	window.addEventListener('mouseleave', () => mouseWorld.value.set(99999, 0, 99999));

	let resizeTimeout;
	window.addEventListener('resize', () => {
		clearTimeout(resizeTimeout);
		resizeTimeout = setTimeout(() => {
			camera.aspect = innerWidth / innerHeight;
			camera.updateProjectionMatrix();
			const dpr = window.innerWidth < 1200 ? 1.5 : Math.min(devicePixelRatio, 2);
			renderer.setPixelRatio(dpr);
			renderer.setSize(innerWidth, innerHeight);
		}, 100);
	});

	// ─── Boot ───────────────────────────────────────────────────────
	await renderer.computeAsync(computeInit);

	renderer.domElement.style.opacity = '0';
	renderer.domElement.style.transition = 'opacity 0.4s ease';
	for (let i = 0; i < 3; i++) {
		renderer.compute(computeUpdate);
		postProcessing.render();
		await new Promise(r => requestAnimationFrame(r));
	}
	renderer.domElement.style.opacity = '1';

	// ─── Camera Path Lerp ───────────────────────────────────────────
	const cameraPath = config.cameraPath || [
		[0.0, 0, 8, 18, 0, 0, 0, 22, 1, 1, 10, 12.5, 5, 1, 40],
		[1.0, 0, 15, 0, 0, 3, 0, 10, 1, 1, 10, 12.5, 5, 1, 40],
	];

	function lerpCam(scrollT) {
		let i = 0;
		for (let j = 1; j < cameraPath.length; j++) {
			if (cameraPath[j][0] >= scrollT) { i = j - 1; break; }
			if (j === cameraPath.length - 1) i = j - 1;
		}
		const a = cameraPath[i], b = cameraPath[Math.min(i + 1, cameraPath.length - 1)];
		const range = b[0] - a[0];
		const t = range > 0 ? Math.max(0, Math.min(1, (scrollT - a[0]) / range)) : 0;
		const ease = t * t * (3 - 2 * t);
		return {
			px: a[1] + (b[1] - a[1]) * ease,
			py: a[2] + (b[2] - a[2]) * ease,
			pz: a[3] + (b[3] - a[3]) * ease,
			lx: a[4] + (b[4] - a[4]) * ease,
			ly: a[5] + (b[5] - a[5]) * ease,
			lz: a[6] + (b[6] - a[6]) * ease,
			fd: a[7] + (b[7] - a[7]) * ease,
			af: a[8] + (b[8] - a[8]) * ease,
			dofOn: a[9] + (b[9] - a[9]) * ease,
			fl: a[10] + (b[10] - a[10]) * ease,
			bk: a[11] + (b[11] - a[11]) * ease,
			afSpd: a[12] + (b[12] - a[12]) * ease,
			afMin: a[13] + (b[13] - a[13]) * ease,
			afMax: a[14] + (b[14] - a[14]) * ease,
		};
	}

	let currentScrollT = 0;
	let targetScrollT = 0;
	let _scrollDirty = false;

	function getScrollProgress() {
		const scrollTop = window.pageYOffset || document.documentElement.scrollTop;
		const docHeight = document.documentElement.scrollHeight;
		const winHeight = window.innerHeight;
		const scrollable = docHeight - winHeight;
		return scrollable > 0 ? Math.min(1, Math.max(0, scrollTop / scrollable)) : 0;
	}

	function syncCameraPathToDOM() {
		const docHeight = document.documentElement.scrollHeight;
		const winHeight = window.innerHeight;
		const scrollable = docHeight - winHeight;
		if (scrollable <= 0) return;
		cameraPath.forEach((kf, i) => {
			const section = document.querySelector(`.section[data-stage="${i}"]`);
			if (section) {
				kf[0] = Math.min(1, Math.max(0, section.offsetTop / scrollable));
			}
		});
		cameraPath[cameraPath.length - 1][0] = 1.0;
	}

	syncCameraPathToDOM();
	window.addEventListener('resize', () => setTimeout(syncCameraPathToDOM, 100));
	window.addEventListener('load', () => {
		setTimeout(syncCameraPathToDOM, 200);
		setTimeout(syncCameraPathToDOM, 1000);
	});

	window.addEventListener('scroll', () => { _scrollDirty = true; }, { passive: true });
	window.addEventListener('touchmove', () => { _scrollDirty = true; }, { passive: true });

	// ─── Reveal ─────────────────────────────────────────────────────
	const revealObserver = new IntersectionObserver((entries) => {
		entries.forEach(entry => {
			if (entry.isIntersecting) {
				const el = entry.target;
				const delay = el.dataset.delay || '0';
				el.classList.add('revealed', `delay-${delay}`);
				revealObserver.unobserve(el);
			}
		});
	}, { threshold: 0.1, rootMargin: '0px 0px -18% 0px' });

	document.querySelectorAll('[data-reveal]').forEach(el => revealObserver.observe(el));

	setTimeout(() => {
		const hint = document.querySelector('.scroll-hint');
		if (hint && !hint.classList.contains('revealed')) {
			hint.classList.add('revealed', 'delay-4');
		}
	}, 800);

	// ─── Progress Bar & Nav ─────────────────────────────────────────
	const progressBar = document.getElementById('progressBar');
	const navFloat = document.getElementById('navFloat');

	// ─── Nav ────────────────────────────────────────────────────────
	const navHamburger = document.getElementById('navHamburger');
	const navMobileOverlay = document.getElementById('navMobileOverlay');
	if (navHamburger && navMobileOverlay) {
		navHamburger.addEventListener('click', () => {
			navHamburger.classList.toggle('open');
			navMobileOverlay.classList.toggle('open');
		});
		navMobileOverlay.querySelectorAll('a').forEach(link => {
			link.addEventListener('click', () => {
				navHamburger.classList.remove('open');
				navMobileOverlay.classList.remove('open');
			});
		});
	}

	// ─── Animate ────────────────────────────────────────────────────
	const clock = new THREE.Clock();
	const lookTarget = new THREE.Vector3();
	let windBurst = 0;

	// Apply optional per-stage color overrides
	const stageColors = config.stageColors || null;

	function applyStageColors(t) {
		if (!stageColors || stageColors.length < 2) return;
		let i = 0;
		for (let j = 1; j < stageColors.length; j++) {
			if (stageColors[j].at >= t) { i = j - 1; break; }
			if (j === stageColors.length - 1) i = j - 1;
		}
		const a = stageColors[i], b = stageColors[Math.min(i + 1, stageColors.length - 1)];
		const range = b.at - a.at;
		const lt = range > 0 ? Math.max(0, Math.min(1, (t - a.at) / range)) : 0;
		const ease = lt * lt * (3 - 2 * lt);
		function lerpColor(c1, c2, t) {
			return new THREE.Color(c1).lerp(new THREE.Color(c2), t);
		}
		if (a.bladeBase) bladeBaseColor.value.copy(lerpColor(a.bladeBase, b.bladeBase, ease));
		if (a.bladeTip) bladeTipColor.value.copy(lerpColor(a.bladeTip, b.bladeTip, ease));
		if (a.goldenTip) goldenTipColor.value.copy(lerpColor(a.goldenTip, b.goldenTip, ease));
		if (a.greenTip) greenTipColor.value.copy(lerpColor(a.greenTip, b.greenTip, ease));
		if (a.mid) midColor.value.copy(lerpColor(a.mid, b.mid, ease));
		if (a.fog !== undefined) fogColor.value.copy(lerpColor(a.fog, b.fog, ease));
		if (a.windSpeed !== undefined) windSpeed.value = a.windSpeed + (b.windSpeed - a.windSpeed) * ease;
		if (a.windAmplitude !== undefined) windAmplitude.value = a.windAmplitude + (b.windAmplitude - a.windAmplitude) * ease;
		if (a.bladeHeight !== undefined) bladeHeight.value = a.bladeHeight + (b.bladeHeight - a.bladeHeight) * ease;
		if (a.fogStart !== undefined) fogStart.value = a.fogStart + (b.fogStart - a.fogStart) * ease;
		if (a.fogEnd !== undefined) fogEnd.value = a.fogEnd + (b.fogEnd - a.fogEnd) * ease;
		if (a.fogIntensity !== undefined) fogIntensity.value = a.fogIntensity + (b.fogIntensity - a.fogIntensity) * ease;
	}

	function animate() {
		const dt = Math.min(clock.getDelta(), 0.05);

		if (_scrollDirty) {
			targetScrollT = getScrollProgress();
			_scrollDirty = false;
		}

		currentScrollT += (targetScrollT - currentScrollT) * Math.min(1, dt * 6);

		const cam = lerpCam(currentScrollT);
		camera.position.set(cam.px, cam.py, cam.pz);
		lookTarget.set(cam.lx, cam.ly, cam.lz);
		camera.lookAt(lookTarget);

		// Apply stage colors
		applyStageColors(currentScrollT);

		// Footer push
		const footer = document.querySelector('.site-footer');
		if (footer) {
			const footerTop = footer.getBoundingClientRect().top;
			if (footerTop < window.innerHeight) {
				renderer.domElement.style.transform = `translateY(-${window.innerHeight - footerTop}px)`;
			} else {
				renderer.domElement.style.transform = '';
			}
		}

		if (progressBar) progressBar.style.width = (currentScrollT * 100) + '%';
		if (navFloat) navFloat.classList.toggle('visible', currentScrollT > 0.03 || config.navAlwaysVisible);

		camSphereWorld.value.set(camera.position.x, 0, camera.position.z);

		const camHeight = camera.position.y;
		const proximityT = Math.max(0, 1 - camHeight / 10);
		const proxCurve = proximityT * proximityT;
		camSphereRadius.value = Math.min(15, 15 * (0.3 + proxCurve * 0.7));
		camSphereStrength.value = 5.9 * (0.1 + proxCurve * 0.9);

		// DoF
		const dofWeight = typeof cam.dofOn === 'number' ? cam.dofOn : 1;
		const shouldDof = dofWeight > 0.5 && !isMobile;
		if (shouldDof !== dofEnabled) {
			dofEnabled = shouldDof;
			rebuildPipeline();
		}
		if (dofEnabled) {
			const autoWeight = typeof cam.af === 'number' ? Math.max(0, Math.min(1, cam.af)) : 0;
			const mouseOnField = mouseWorld.value.x < 9000;
			const afSpeed = cam.afSpd || 5.0;
			const afMin = cam.afMin || 0.5;
			const afMax = cam.afMax || 40.0;
			let rawAutoFocus = mouseOnField ? mouseFocusDist : Math.max(0.5, Math.sqrt(cam.py * cam.py + cam.pz * cam.pz) * 0.9);
			rawAutoFocus = Math.max(afMin, Math.min(afMax, rawAutoFocus));
			autoFocusSmoothed += (rawAutoFocus - autoFocusSmoothed) * Math.min(1, dt * afSpeed);
			const targetFocus = cam.fd * (1 - autoWeight) + autoFocusSmoothed * autoWeight;
			focusDistanceU.value += (targetFocus - focusDistanceU.value) * Math.min(1, dt * 8);
			focalLengthU.value += (cam.fl - focalLengthU.value) * Math.min(1, dt * 6);
			bokehScaleU.value += (cam.bk - bokehScaleU.value) * Math.min(1, dt * 6);
		}

		// Scroll hint fade
		const scrollHint = document.querySelector('.scroll-hint');
		if (scrollHint) scrollHint.style.opacity = Math.max(0, 1 - currentScrollT * 15);

		renderer.compute(computeUpdate);
		postProcessing.render();
	}

	renderer.setAnimationLoop(animate);

	return { scene, camera, renderer, windBurst: (v) => { windBurst = v; } };
}
