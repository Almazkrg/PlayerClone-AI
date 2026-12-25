import { useEffect, useRef } from "react";
import Chart from "chart.js/auto";
import type { ChartConfiguration } from "chart.js";
Chart.defaults.color = "#b8b9bf";
Chart.defaults.borderColor = "#ffffff16";
export function Plot({
  config,
  title,
}: {
  config: ChartConfiguration;
  title: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    const chart = new Chart(ref.current, {
      ...config,
      options: {
        responsive: true,
        maintainAspectRatio: false,
        animation: false,
        ...config.options,
      },
    });
    return () => chart.destroy();
  }, [config]);
  return (
    <div className="plot">
      <canvas ref={ref} role="img" aria-label={title} />
    </div>
  );
}
