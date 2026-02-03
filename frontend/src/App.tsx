import { ImageUploader } from "./components/ImageUploader";
import { ScaleSelector } from "./components/ScaleSelector";
import { ProcessingStatus } from "./components/ProcessingStatus";
import { ResultViewer } from "./components/ResultViewer";
import { useUpscale } from "./hooks/useUpscale";

function App() {
  const {
    file,
    preview,
    result,
    scale,
    isProcessing,
    error,
    imageInfo,
    setFile,
    setScale,
    processImage,
    reset,
    downloadResult,
  } = useUpscale();

  return (
    <div className="app">
      <header className="app-header">
        <h1>UpscaleIt</h1>
        <p>Hybrid AI upscaling — sharp text, enhanced photos</p>
      </header>

      {!result && (
        <ImageUploader
          onFileSelect={setFile}
          preview={preview}
          imageInfo={imageInfo}
          disabled={isProcessing}
        />
      )}

      {file && !result && !isProcessing && (
        <>
          <ScaleSelector
            scale={scale}
            onScaleChange={setScale}
            disabled={isProcessing}
          />
          <div className="actions">
            <button
              className="btn-primary"
              onClick={processImage}
              disabled={isProcessing}
            >
              Upscale {scale}x
            </button>
            <button className="btn-secondary" onClick={reset}>
              Clear
            </button>
          </div>
        </>
      )}

      {isProcessing && <ProcessingStatus />}

      {error && <div className="error-message">{error}</div>}

      {result && preview && (
        <ResultViewer
          original={preview}
          result={result}
          onDownload={downloadResult}
          onReset={reset}
        />
      )}
    </div>
  );
}

export default App;
