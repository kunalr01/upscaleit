import { useCallback } from "react";
import { useDropzone } from "react-dropzone";

interface ImageUploaderProps {
  onFileSelect: (file: File | null) => void;
  preview: string | null;
  imageInfo: { width: number; height: number; size: string } | null;
  disabled: boolean;
}

export function ImageUploader({
  onFileSelect,
  preview,
  imageInfo,
  disabled,
}: ImageUploaderProps) {
  const onDrop = useCallback(
    (acceptedFiles: File[]) => {
      if (acceptedFiles.length > 0) {
        onFileSelect(acceptedFiles[0]);
      }
    },
    [onFileSelect]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      "image/png": [".png"],
      "image/jpeg": [".jpg", ".jpeg"],
      "image/webp": [".webp"],
    },
    maxFiles: 1,
    disabled,
  });

  if (preview && imageInfo) {
    return (
      <div className="preview-container">
        <img src={preview} alt="Preview" className="preview-image" />
        <div className="preview-info">
          <span>
            {imageInfo.width} x {imageInfo.height}
          </span>
          <span>{imageInfo.size}</span>
        </div>
      </div>
    );
  }

  return (
    <div
      {...getRootProps()}
      className={`dropzone ${isDragActive ? "active" : ""}`}
    >
      <input {...getInputProps()} />
      <p>
        <strong>Drop an image here</strong> or click to browse
      </p>
      <p className="hint">PNG, JPEG, or WebP — max 10 MB, max 4096x4096</p>
    </div>
  );
}
