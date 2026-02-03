import { useState, useCallback } from "react";
import { upscaleImage } from "../api/upscale";

interface UseUpscaleState {
  file: File | null;
  preview: string | null;
  result: string | null;
  scale: number;
  isProcessing: boolean;
  error: string | null;
  imageInfo: { width: number; height: number; size: string } | null;
}

const MAX_FILE_SIZE = 10 * 1024 * 1024; // 10 MB
const MAX_RESOLUTION = 4096;
const ALLOWED_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);

function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function useUpscale() {
  const [state, setState] = useState<UseUpscaleState>({
    file: null,
    preview: null,
    result: null,
    scale: 2,
    isProcessing: false,
    error: null,
    imageInfo: null,
  });

  const setFile = useCallback((file: File | null) => {
    // Clean up previous preview/result URLs
    setState((prev) => {
      if (prev.preview) URL.revokeObjectURL(prev.preview);
      if (prev.result) URL.revokeObjectURL(prev.result);
      return prev;
    });

    if (!file) {
      setState({
        file: null,
        preview: null,
        result: null,
        scale: 2,
        isProcessing: false,
        error: null,
        imageInfo: null,
      });
      return;
    }

    // Client-side validation
    if (!ALLOWED_TYPES.has(file.type)) {
      setState((prev) => ({
        ...prev,
        error: "Unsupported format. Please use PNG, JPEG, or WebP.",
        file: null,
        preview: null,
        imageInfo: null,
      }));
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      setState((prev) => ({
        ...prev,
        error: `File too large (${formatFileSize(file.size)}). Maximum: 10 MB.`,
        file: null,
        preview: null,
        imageInfo: null,
      }));
      return;
    }

    // Check resolution
    const img = new Image();
    const previewUrl = URL.createObjectURL(file);
    img.onload = () => {
      if (img.width > MAX_RESOLUTION || img.height > MAX_RESOLUTION) {
        URL.revokeObjectURL(previewUrl);
        setState((prev) => ({
          ...prev,
          error: `Image too large (${img.width}x${img.height}). Maximum: ${MAX_RESOLUTION}x${MAX_RESOLUTION}.`,
          file: null,
          preview: null,
          imageInfo: null,
        }));
        return;
      }

      setState((prev) => ({
        ...prev,
        file,
        preview: previewUrl,
        result: null,
        error: null,
        imageInfo: {
          width: img.width,
          height: img.height,
          size: formatFileSize(file.size),
        },
      }));
    };
    img.onerror = () => {
      URL.revokeObjectURL(previewUrl);
      setState((prev) => ({
        ...prev,
        error: "Failed to load image.",
        file: null,
        preview: null,
        imageInfo: null,
      }));
    };
    img.src = previewUrl;
  }, []);

  const setScale = useCallback((scale: number) => {
    setState((prev) => ({ ...prev, scale }));
  }, []);

  const processImage = useCallback(async () => {
    if (!state.file) return;

    setState((prev) => ({ ...prev, isProcessing: true, error: null, result: null }));

    try {
      const blob = await upscaleImage(state.file, state.scale);
      const resultUrl = URL.createObjectURL(blob);
      setState((prev) => ({
        ...prev,
        result: resultUrl,
        isProcessing: false,
      }));
    } catch (err: unknown) {
      let message = "Upscaling failed. Please try again.";
      if (err && typeof err === "object" && "response" in err) {
        const axiosErr = err as { response?: { status: number; data: Blob } };
        if (axiosErr.response) {
          const { status, data } = axiosErr.response;
          if (status === 413) {
            message = "Image exceeds server size limits.";
          } else if (status === 422) {
            try {
              const text = await data.text();
              const parsed = JSON.parse(text);
              message = parsed.detail || message;
            } catch {
              // use default message
            }
          }
        }
      }
      setState((prev) => ({
        ...prev,
        isProcessing: false,
        error: message,
      }));
    }
  }, [state.file, state.scale]);

  const reset = useCallback(() => {
    setState((prev) => {
      if (prev.preview) URL.revokeObjectURL(prev.preview);
      if (prev.result) URL.revokeObjectURL(prev.result);
      return {
        file: null,
        preview: null,
        result: null,
        scale: 2,
        isProcessing: false,
        error: null,
        imageInfo: null,
      };
    });
  }, []);

  const downloadResult = useCallback(() => {
    if (!state.result) return;
    const a = document.createElement("a");
    a.href = state.result;
    a.download = `upscaled_${state.scale}x.png`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  }, [state.result, state.scale]);

  return {
    ...state,
    setFile,
    setScale,
    processImage,
    reset,
    downloadResult,
  };
}
