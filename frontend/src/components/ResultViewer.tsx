import {
  ReactCompareSlider,
  ReactCompareSliderImage,
} from "react-compare-slider";

interface ResultViewerProps {
  original: string;
  result: string;
  onDownload: () => void;
  onReset: () => void;
}

export function ResultViewer({
  original,
  result,
  onDownload,
  onReset,
}: ResultViewerProps) {
  return (
    <div className="result-viewer">
      <div className="comparison-container">
        <ReactCompareSlider
          itemOne={
            <ReactCompareSliderImage src={original} alt="Original" />
          }
          itemTwo={
            <ReactCompareSliderImage src={result} alt="Upscaled" />
          }
        />
      </div>
      <div className="result-actions">
        <button className="btn-primary" onClick={onDownload}>
          Download
        </button>
        <button className="btn-secondary" onClick={onReset}>
          Upload new image
        </button>
      </div>
    </div>
  );
}
