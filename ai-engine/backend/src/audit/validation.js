export class MetadataValidationError extends Error {
  constructor(message) {
    super(message);
    this.name = "MetadataValidationError";
    this.code = "invalid_metadata";
    this.status = 400;
  }
}

export const FORBIDDEN_KEYS = new Set([
  "frame",
  "frames",
  "frame_image",
  "frame_bytes",
  "camera_frame",
  "image",
  "images",
  "image_data",
  "image_bytes",
  "image_b64",
  "image_path",
  "pixels",
  "pixel_data",
  "video",
  "video_data",
  "video_bytes",
  "video_path",
  "raw_frame",
  "raw_frames",
  "raw_image",
  "raw_video",
  "raw_image_path",
  "raw_video_path",
  "raw_frame_path",
  "raw_bytes",
  "base64",
]);

export const MASKED_REFERENCE_KEYS = new Set([
  "masked_preview_path",
  "masked_image_path",
  "masked_video_path",
  "masked_image_reference",
]);

function isMaskedReferencePath(value) {
  const text = String(value).trim().replace(/\\/g, "/");
  if (!text) {
    return false;
  }
  const lowered = text.toLowerCase();
  if (lowered.startsWith("data:") || lowered.startsWith("http://") || lowered.startsWith("https://")) {
    return false;
  }
  if (text.includes("\u0000") || text.split("/").includes("..")) {
    return false;
  }
  const parts = text.split("/").filter(Boolean);
  if (parts.length === 0) {
    return false;
  }
  const parentParts = parts.slice(0, -1).map((part) => part.toLowerCase());
  if (parentParts.includes("privacy")) {
    return true;
  }
  return parts[parts.length - 1].toLowerCase().includes("masked");
}

export function checkKey(key, where = "payload") {
  const lowered = String(key).trim().toLowerCase();
  if (FORBIDDEN_KEYS.has(lowered) || lowered.startsWith("raw_")) {
    throw new MetadataValidationError(
      `${where} key ${key} is not allowed. The API accepts metadata and approved masked-image references only.`
    );
  }
}

function checkValue(value, where) {
  if (value === null || typeof value === "boolean" || Number.isInteger(value)) {
    return;
  }
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new MetadataValidationError(`${where} must not contain NaN or infinity.`);
    }
    return;
  }
  if (typeof value === "string") {
    if (value.trim().toLowerCase().startsWith("data:")) {
      throw new MetadataValidationError(`${where} contains an inline data URI. Raw frames are not allowed.`);
    }
    return;
  }
  if (value instanceof ArrayBuffer || (typeof ArrayBuffer !== "undefined" && ArrayBuffer.isView && ArrayBuffer.isView(value))) {
    throw new MetadataValidationError(`${where} contains binary data. Only metadata is allowed, never frames.`);
  }
  if (Array.isArray(value)) {
    value.forEach((item, index) => checkValue(item, `${where}[${index}]`));
    return;
  }
  if (value && typeof value === "object") {
    for (const [key, item] of Object.entries(value)) {
      if (typeof key !== "string" || key.trim() === "") {
        throw new MetadataValidationError(`${where} keys must be non-empty strings.`);
      }
      checkKey(key, where);
      checkValue(item, `${where}.${key}`);
    }
    return;
  }
  throw new MetadataValidationError(`${where} contains ${typeof value}, which is not JSON metadata.`);
}

export function validateMaskedReferences(payload) {
  function visit(value, where) {
    if (Array.isArray(value)) {
      value.forEach((item, index) => visit(item, `${where}[${index}]`));
      return;
    }
    if (value && typeof value === "object") {
      for (const [key, item] of Object.entries(value)) {
        const lowered = String(key).trim().toLowerCase();
        if (MASKED_REFERENCE_KEYS.has(lowered)) {
          if (item === null) {
            continue;
          }
          if (typeof item !== "string") {
            throw new MetadataValidationError(`${where}.${key} must be a string path to a masked image or None.`);
          }
          if (!isMaskedReferencePath(item)) {
            throw new MetadataValidationError(
              `${where}.${key} is not an approved masked-image reference. Use a Module 2 masked output path under the privacy folder or a file with 'masked' in its name.`
            );
          }
        }
        visit(item, `${where}.${key}`);
      }
    }
  }
  visit(payload, "payload");
}

export function validateEventPayload(payload) {
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new MetadataValidationError("Request body must be a JSON object with event metadata.");
  }
  checkValue(payload, "payload");
  validateMaskedReferences(payload);
  return payload;
}