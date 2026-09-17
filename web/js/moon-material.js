// The globe's surface, lit the way the Moon is.
//
// Lunar regolith is not a matte ball: its brightness follows the
// Lommel-Seeliger law, mu0 / (mu0 + mu), so the full disc stays bright right
// out to the limb instead of darkening. Relief comes from a normal map baked
// from the LOLA + Kaguya DEM, and the night side keeps a faint cool Earthshine.

import * as THREE from "../vendor/three.module.min.js";

const vertexShader = /* glsl */ `
  varying vec2 vUv;
  varying vec3 vNormalW;
  varying vec3 vPositionW;
  varying vec3 vPoleW;

  void main() {
    vUv = uv;
    vec4 world = modelMatrix * vec4(position, 1.0);
    vPositionW = world.xyz;
    vNormalW = normalize(mat3(modelMatrix) * normal);
    vPoleW = normalize(mat3(modelMatrix) * vec3(0.0, 1.0, 0.0));
    gl_Position = projectionMatrix * viewMatrix * world;
  }
`;

const fragmentShader = /* glsl */ `
  uniform sampler2D map;
  uniform sampler2D normalMap;
  uniform vec3 sunDirection;
  uniform float sunIntensity;
  uniform float reliefStrength;
  uniform float earthshine;
  uniform float opacity;

  varying vec2 vUv;
  varying vec3 vNormalW;
  varying vec3 vPositionW;
  varying vec3 vPoleW;

  void main() {
    vec3 n = normalize(vNormalW);
    // Tangent frame: east along increasing longitude, north toward the pole.
    // Degenerate at the poles, where the baked relief is already faded out.
    vec3 east = cross(vPoleW, n);
    float eastLength = length(east);
    east = eastLength > 1e-4 ? east / eastLength : vec3(1.0, 0.0, 0.0);
    vec3 north = cross(n, east);

    vec3 t = texture2D(normalMap, vUv).xyz * 2.0 - 1.0;
    t.xy *= reliefStrength;
    vec3 surface = normalize(east * t.x + north * t.y + n * max(t.z, 0.05));

    vec3 L = normalize(sunDirection);
    vec3 V = normalize(cameraPosition - vPositionW);
    float mu0 = max(dot(surface, L), 0.0);
    float mu = max(dot(n, V), 0.0);
    float geometric = dot(n, L);

    float lommelSeeliger = mu0 / (mu0 + mu + 0.04);
    float terminator = smoothstep(-0.05, 0.10, geometric);
    vec3 albedo = texture2D(map, vUv).rgb;

    float night = earthshine * (1.0 - smoothstep(-0.2, 0.15, geometric));
    vec3 light = vec3(lommelSeeliger * terminator * sunIntensity)
               + night * vec3(0.020, 0.023, 0.030);

    gl_FragColor = vec4(albedo * light, opacity);
    #include <tonemapping_fragment>
    #include <colorspace_fragment>
  }
`;

export function createMoonMaterial({ sunIntensity = 1.25, earthshine = 1.0, reliefStrength = 1.0 } = {}) {
  return new THREE.ShaderMaterial({
    vertexShader,
    fragmentShader,
    transparent: true,
    uniforms: {
      map: { value: null },
      normalMap: { value: null },
      sunDirection: { value: new THREE.Vector3(1, 0.3, 0.4).normalize() },
      sunIntensity: { value: sunIntensity },
      reliefStrength: { value: reliefStrength },
      earthshine: { value: earthshine },
      opacity: { value: 1 },
    },
  });
}
