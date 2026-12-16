import type { InferenceSession, Tensor } from "onnxruntime-web";

export type GenderLabel = "Male" | "Female";

export type Prediction = {
  label: GenderLabel;
  confidence: number;
  maleScore: number;
  femaleScore: number;
};

const ONNX_URL = "/model/gender.onnx";
const IMG_SIZE = 160;

let sessionPromise: Promise<InferenceSession> | null = null;

async function getSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const ort = await import("onnxruntime-web");
      // Serve WASM from jsDelivr matching installed package major.minor
      ort.env.wasm.wasmPaths =
        "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
      return ort.InferenceSession.create(ONNX_URL, {
        executionProviders: ["wasm"],
      });
    })();
  }
  return sessionPromise;
}

export async function loadModel() {
  return getSession();
}

function imageToFloatNHWC(image: HTMLImageElement): Float32Array {
  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas unavailable");

  const side = Math.min(image.naturalWidth, image.naturalHeight);
  const sx = (image.naturalWidth - side) / 2;
  const sy = (image.naturalHeight - side) / 2;
  ctx.drawImage(image, sx, sy, side, side, 0, 0, IMG_SIZE, IMG_SIZE);

  const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
  const float = new Float32Array(IMG_SIZE * IMG_SIZE * 3);
  let i = 0;
  for (let p = 0; p < data.length; p += 4) {
    float[i++] = data[p] / 127.5 - 1;
    float[i++] = data[p + 1] / 127.5 - 1;
    float[i++] = data[p + 2] / 127.5 - 1;
  }
  return float;
}

export async function predictGender(image: HTMLImageElement): Promise<Prediction> {
  const ort = await import("onnxruntime-web");
  const session = await getSession();
  const data = imageToFloatNHWC(image);

  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const tensor = new ort.Tensor("float32", data, [1, IMG_SIZE, IMG_SIZE, 3]);

  const outputs = await session.run({ [inputName]: tensor });
  const out = outputs[outputName] as Tensor;
  const femaleProb = Number((out.data as Float32Array)[0]);

  const maleScore = 1 - femaleProb;
  const femaleScore = femaleProb;
  const isFemale = femaleProb >= 0.5;

  return {
    label: isFemale ? "Female" : "Male",
    confidence: isFemale ? femaleScore : maleScore,
    maleScore,
    femaleScore,
  };
}

export function resetModelCache() {
  sessionPromise = null;
}
