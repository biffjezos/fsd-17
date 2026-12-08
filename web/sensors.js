// Phone orientation sensors -> camera rotation (camera-to-world, GL convention).
import { IDENTITY, mul3, rotX, rotY, rotZ } from './geometry.js';

// ---- device orientation (gyro) -> camera rotation, so the scene persists as you turn on the spot ----
// Position is assumed fixed (you turn on the spot); rotation comes from the phone's sensors.
export const sensor = { ok: false, a: 0, b: 0, g: 0, listening: false };
function onOrient(e) {
  if (e.alpha == null || e.beta == null || e.gamma == null) return;
  sensor.ok = true; sensor.a = e.alpha; sensor.b = e.beta; sensor.g = e.gamma;
}
export async function startSensors() {
  if (sensor.listening) return;
  try {
    if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {
      await DeviceOrientationEvent.requestPermission();   // iOS: must be called from a tap
    }
  } catch { /* denied: the camera then stays fixed */ }
  window.addEventListener('deviceorientation', onOrient);
  sensor.listening = true;
}
/** Camera-to-world matrix (column-major, GL: y up, camera looks down -Z) from the phone's orientation. */
export function sensorPose(rotated, enabled = true) {
  if (!sensor.ok || !enabled) return IDENTITY;   // footage: the phone's own gyro says nothing about the recording
  const d = Math.PI / 180;
  const screenAngle = (screen.orientation ? screen.orientation.angle : window.orientation || 0) * d;
  let R = mul3(mul3(rotZ(sensor.a * d), rotX(sensor.b * d)), rotY(sensor.g * d));   // device -> earth (E, N, U)
  R = mul3(R, rotZ(-screenAngle));                                                    // screen rotation
  if (rotated) R = mul3(R, rotZ(Math.PI / 2));                                        // frame rotated by the Orient setting
  const W = [[1, 0, 0], [0, 0, 1], [0, -1, 0]];                                       // earth -> GL world
  R = mul3(W, R);
  return (Float32Array.from([R[0][0], R[1][0], R[2][0], 0, R[0][1], R[1][1], R[2][1], 0, R[0][2], R[1][2], R[2][2], 0, 0, 0, 0, 1]));
}

