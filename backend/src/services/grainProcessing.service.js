import { spawn, spawnSync } from 'child_process';
import fs from 'fs';
import os from 'os';
import path from 'path';
import { fileURLToPath } from 'url';

import { grainDefaultParams, grainParamFields } from '../config/grain.defaults.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const backendRoot = path.resolve(__dirname, '..', '..');
const workerScript = path.join(backendRoot, 'python', 'analyze_grains.py');

const PYTHON_TIMEOUT_MS = parseInt(process.env.GRAIN_PROCESS_TIMEOUT_MS || '300000', 10);
const MAX_CONCURRENT_WORKERS = Math.max(1, parseInt(process.env.GRAIN_MAX_CONCURRENT_WORKERS || '1', 10));

let activeWorkers = 0;
const workerQueue = [];

const enqueueWorkerTask = (task) => new Promise((resolve, reject) => {
  const run = () => {
    activeWorkers += 1;
    Promise.resolve()
      .then(task)
      .then(resolve, reject)
      .finally(() => {
        activeWorkers -= 1;
        const next = workerQueue.shift();
        if (next) next();
      });
  };
  if (activeWorkers < MAX_CONCURRENT_WORKERS) {
    run();
  } else {
    workerQueue.push(run);
  }
});

const requestOverrideFields = new Set([
  ...Object.keys(grainDefaultParams),
  ...grainParamFields.numeric,
  ...grainParamFields.boolean,
  ...grainParamFields.string,
]);

export const analyzeGrainImageBuffer = async ({ filePath, buffer, originalName, params }) => {
  let targetPath = filePath;
  let tempDir = null;

  try {
    if (!targetPath) {
      if (!buffer?.length) {
        const error = new Error('Không có dữ liệu ảnh đầu vào');
        error.statusCode = 400;
        throw error;
      }
      tempDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'seed-grain-'));
      const extension = safeExtension(originalName);
      targetPath = path.join(tempDir, `input${extension}`);
      await fs.promises.writeFile(targetPath, buffer);
    }

    const normalized = normalizeGrainParams(params);
    const payload = await enqueueWorkerTask(() => runPythonWorker(targetPath, normalized));
    if (!payload.ok) {
      const error = new Error(payload.error || 'Phân tích ảnh thất bại');
      error.statusCode = 422;
      throw error;
    }
    return payload.data;
  } finally {
    if (tempDir) {
      fs.promises.rm(tempDir, { recursive: true, force: true }).catch(() => {});
    } else if (filePath) {
      fs.promises.unlink(filePath).catch(() => {});
    }
  }
};

export const getGrainWorkerInfo = () => ({
  python: resolvePythonExecutable(),
  workerScript,
  timeoutMs: PYTHON_TIMEOUT_MS,
  defaultParams: grainDefaultParams,
});

const runPythonWorker = (imagePath, params) => new Promise((resolve, reject) => {
  const python = resolvePythonExecutable();
  const child = spawn(python, [
    workerScript,
    '--image',
    imagePath,
    '--params-json',
    JSON.stringify(params),
  ], {
    cwd: backendRoot,
    windowsHide: true,
    env: {
      ...process.env,
      MALLOC_ARENA_MAX: process.env.MALLOC_ARENA_MAX || '2',
      OMP_NUM_THREADS: process.env.OMP_NUM_THREADS || '1',
      OPENBLAS_NUM_THREADS: process.env.OPENBLAS_NUM_THREADS || '1',
      MKL_NUM_THREADS: process.env.MKL_NUM_THREADS || '1',
      NUMEXPR_NUM_THREADS: process.env.NUMEXPR_NUM_THREADS || '1',
      OPENCV_OPENCL_RUNTIME: process.env.OPENCV_OPENCL_RUNTIME || 'disabled',
    },
  });

  const stdoutChunks = [];
  const stderrChunks = [];
  let settled = false;

  const timer = setTimeout(() => {
    settled = true;
    child.kill('SIGKILL');
    const error = new Error('Xử lý ảnh quá thời gian cho phép');
    error.statusCode = 504;
    reject(error);
  }, PYTHON_TIMEOUT_MS);

  child.stdout.on('data', (chunk) => {
    stdoutChunks.push(chunk);
  });

  child.stderr.on('data', (chunk) => {
    stderrChunks.push(chunk);
  });

  child.on('error', (err) => {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    const error = new Error(`Không chạy được Python worker: ${err.message}`);
    error.statusCode = 500;
    reject(error);
  });

  child.on('close', (code, signal) => {
    if (settled) return;
    settled = true;
    clearTimeout(timer);

    const stdout = Buffer.concat(stdoutChunks).toString('utf8');
    const stderr = Buffer.concat(stderrChunks).toString('utf8');

    if (signal === 'SIGKILL' || code === 137) {
      const error = new Error('Máy chủ thiếu bộ nhớ khi xử lý ảnh. Vui lòng thử lại với ảnh nhỏ hơn.');
      error.statusCode = 503;
      reject(error);
      return;
    }

    try {
      const jsonStart = stdout.indexOf('{"ok"');
      const jsonText = jsonStart >= 0 ? stdout.slice(jsonStart) : stdout;
      const parsed = JSON.parse(jsonText || '{}');
      if (code !== 0 && parsed?.error) {
        const error = new Error(`${parsed.error}${stderr ? ` (${stderr.trim()})` : ''}`);
        error.statusCode = 422;
        reject(error);
        return;
      }
      resolve(parsed);
    } catch {
      const error = new Error(`Python worker trả dữ liệu không hợp lệ${stderr ? `: ${stderr.trim()}` : ''}`);
      error.statusCode = 500;
      reject(error);
    }
  });
});

export const normalizeGrainParams = (params = {}) => {
  const normalized = { ...grainDefaultParams };
  for (const [key, value] of Object.entries(params)) {
    if (value === undefined || value === null || value === '') continue;
    if (!requestOverrideFields.has(key)) continue;

    if (grainParamFields.numeric.has(key)) {
      const parsed = Number(value);
      if (Number.isFinite(parsed)) normalized[key] = parsed;
      continue;
    }

    if (grainParamFields.boolean.has(key)) {
      normalized[key] = value === true || value === 'true' || value === '1' || value === 1;
      continue;
    }

    if (grainParamFields.string.has(key)) {
      normalized[key] = String(value).trim();
    }
  }
  return normalized;
};

const safeExtension = (name = '') => {
  const ext = path.extname(name).toLowerCase();
  if (['.jpg', '.jpeg', '.png'].includes(ext)) return ext;
  return '.png';
};

const resolvePythonExecutable = () => {
  if (process.env.GRAIN_PYTHON_BIN) return process.env.GRAIN_PYTHON_BIN;

  const winVenv = path.join(backendRoot, '.venv', 'Scripts', 'python.exe');
  const posixVenv = path.join(backendRoot, '.venv', 'bin', 'python');
  if (isUsablePython(winVenv)) return winVenv;
  if (isUsablePython(posixVenv)) return posixVenv;
  return process.platform === 'win32' ? 'python' : 'python3';
};

const isUsablePython = (candidate) => {
  if (!fs.existsSync(candidate)) return false;
  const result = spawnSync(candidate, ['--version'], {
    windowsHide: true,
    timeout: 3000,
    stdio: 'ignore',
  });
  return result.status === 0;
};
