import type { ParsedWavMetadata } from '../types/decisense';

function readAscii(view: DataView, offset: number, length: number): string {
  let out = '';
  for (let i = 0; i < length; i += 1) {
    out += String.fromCharCode(view.getUint8(offset + i));
  }
  return out;
}

/**
 * Parses a RIFF/WAVE file header in the browser (PCM format 1 or IEEE float 3)
 * and extracts normalized peak envelope bins for monochrome waveform preview.
 */
export function parseWavBuffer(
  buffer: ArrayBuffer,
  fileName: string,
  binCount = 80,
): ParsedWavMetadata {
  if (buffer.byteLength < 44) {
    throw new Error('File is smaller than a 44-byte RIFF/WAVE header.');
  }

  const view = new DataView(buffer);
  const riff = readAscii(view, 0, 4);
  const wave = readAscii(view, 8, 4);
  if (riff !== 'RIFF' || wave !== 'WAVE') {
    throw new Error('Not a valid RIFF/WAVE (.wav) audio file.');
  }

  let offset = 12;
  let audioFormat = 0;
  let channels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= buffer.byteLength) {
    const chunkId = readAscii(view, offset, 4);
    const chunkSize = view.getUint32(offset + 4, true);
    const payloadOffset = offset + 8;

    if (chunkId === 'fmt ' && chunkSize >= 16 && payloadOffset + 16 <= buffer.byteLength) {
      audioFormat = view.getUint16(payloadOffset, true);
      channels = view.getUint16(payloadOffset + 2, true);
      sampleRate = view.getUint32(payloadOffset + 4, true);
      bitsPerSample = view.getUint16(payloadOffset + 14, true);
    } else if (chunkId === 'data') {
      dataOffset = payloadOffset;
      dataSize = Math.min(chunkSize, buffer.byteLength - payloadOffset);
      break;
    }

    const paddedSize = chunkSize + (chunkSize % 2);
    offset = payloadOffset + paddedSize;
  }

  if (channels <= 0 || sampleRate <= 0 || bitsPerSample <= 0) {
    throw new Error('Missing or invalid WAV fmt chunk metadata.');
  }
  if (dataOffset < 0 || dataSize <= 0) {
    throw new Error('WAV file contains 0 audio data frames.');
  }

  const bytesPerSample = bitsPerSample / 8;
  const totalFrames = Math.floor(dataSize / (channels * bytesPerSample));
  if (totalFrames <= 0) {
    throw new Error('WAV file contains 0 playable audio frames.');
  }

  const durationSec = Number((totalFrames / sampleRate).toFixed(2));
  const formatLabel =
    audioFormat === 1
      ? `PCM ${bitsPerSample}-bit`
      : audioFormat === 3
        ? `IEEE Float ${bitsPerSample}-bit`
        : `WAV Format ${audioFormat} (${bitsPerSample}-bit)`;

  const envelopeBins = extractEnvelope(
    view,
    dataOffset,
    totalFrames,
    channels,
    audioFormat,
    bitsPerSample,
    binCount,
  );

  return {
    fileName,
    fileSizeBytes: buffer.byteLength,
    audioFormat,
    formatLabel,
    channels,
    sampleRate,
    bitsPerSample,
    durationSec,
    envelopeBins,
  };
}

function readSampleNormalized(
  view: DataView,
  bytePos: number,
  audioFormat: number,
  bitsPerSample: number,
): number {
  if (audioFormat === 3 && bitsPerSample === 32) {
    return Math.min(1, Math.abs(view.getFloat32(bytePos, true)));
  }
  if (audioFormat === 3 && bitsPerSample === 64) {
    return Math.min(1, Math.abs(view.getFloat64(bytePos, true)));
  }
  if (bitsPerSample === 16) {
    return Math.abs(view.getInt16(bytePos, true)) / 32768;
  }
  if (bitsPerSample === 32) {
    return Math.abs(view.getInt32(bytePos, true)) / 2147483648;
  }
  if (bitsPerSample === 8) {
    return Math.abs(view.getUint8(bytePos) - 128) / 128;
  }
  return 0;
}

function extractEnvelope(
  view: DataView,
  dataOffset: number,
  totalFrames: number,
  channels: number,
  audioFormat: number,
  bitsPerSample: number,
  binCount: number,
): number[] {
  const supported =
    (audioFormat === 1 && (bitsPerSample === 8 || bitsPerSample === 16 || bitsPerSample === 32)) ||
    (audioFormat === 3 && (bitsPerSample === 32 || bitsPerSample === 64));

  if (!supported) {
    return Array.from({ length: binCount }, () => 0);
  }

  const bytesPerSample = bitsPerSample / 8;
  const frameStride = channels * bytesPerSample;
  const framesPerBin = Math.max(1, Math.floor(totalFrames / binCount));
  const sampleStep = Math.max(1, Math.floor(framesPerBin / 40));
  const bins: number[] = [];

  for (let b = 0; b < binCount; b += 1) {
    const startFrame = b * framesPerBin;
    const endFrame = b === binCount - 1 ? totalFrames : Math.min(totalFrames, (b + 1) * framesPerBin);
    let peak = 0;
    for (let f = startFrame; f < endFrame; f += sampleStep) {
      const bytePos = dataOffset + f * frameStride;
      if (bytePos + bytesPerSample > view.byteLength) break;
      const amp = readSampleNormalized(view, bytePos, audioFormat, bitsPerSample);
      if (amp > peak) peak = amp;
    }
    bins.push(Number(peak.toFixed(3)));
  }

  return bins;
}
