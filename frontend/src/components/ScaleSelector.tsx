interface ScaleSelectorProps {
  scale: number;
  onScaleChange: (scale: number) => void;
  disabled: boolean;
}

export function ScaleSelector({
  scale,
  onScaleChange,
  disabled,
}: ScaleSelectorProps) {
  return (
    <div className="scale-selector">
      <button
        className={`scale-btn ${scale === 2 ? "selected" : ""}`}
        onClick={() => onScaleChange(2)}
        disabled={disabled}
      >
        2x
      </button>
      <button
        className={`scale-btn ${scale === 4 ? "selected" : ""}`}
        onClick={() => onScaleChange(4)}
        disabled={disabled}
      >
        4x
      </button>
    </div>
  );
}
