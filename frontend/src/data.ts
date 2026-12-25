import { useEffect, useState } from "react";
export type Row = Record<string, string>;
export type Circuit = {
  id: string;
  name: string;
  line: number[][];
  width: number;
  start: number[];
  ellipse: number[] | null;
};
export type Dataset = {
  rows: number;
  hz: number;
  sessions: Row[];
  splits: { split: string; sessions: number; observations: number }[];
};
export type Scores = {
  joint: number;
  steering: { accuracy: number; macro_f1: number; confusion: number[][] };
  throttle: Scores["steering"];
  action_distribution_similarity: number;
};
export type Models = {
  metrics: {
    winner: string;
    selection: string;
    validation: Record<string, { selected: number }>;
    test: Record<string, Scores & { per_player: Record<string, Scores> }>;
  };
  latency: Record<string, number>;
};
export type Drivers = {
  profiles: {
    fields: string[];
    players: Record<string, number[]>;
    training_sessions: Record<string, number>;
  };
  metrics: {
    selected_k: number;
    selected_components: number;
    explained_variance_ratio: number[];
    ari_by_split: Record<string, number>;
  };
  points: Row[];
};
export const nice = (s: string) =>
  s
    .replace("synthetic_driver_", "Driver ")
    .replaceAll("_", " ")
    .replace(/\b(rf|mlp|ai)\b/gi, (v) => v.toUpperCase())
    .replace(/^./, (v) => v.toUpperCase());
export const pct = (v: number) => `${(100 * v).toFixed(1)}%`;
export function useAPI<T>(path: string | null) {
  const [state, set] = useState<{ path: string; data?: T; error?: string }>({
    path: "",
  });
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    fetch("/api/" + path, { signal: controller.signal })
      .then(async (r) => {
        if (!r.ok) throw Error((await r.json()).detail || r.statusText);
        return r.json();
      })
      .then((data) => set({ path, data }))
      .catch((e) => {
        if (!controller.signal.aborted) set({ path, error: String(e.message) });
      });
    return () => controller.abort();
  }, [path]);
  return state.path === path ? state : { path: path || "" };
}
