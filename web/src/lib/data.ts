import { useEffect, useState } from "react";
import type { FeatureShard, TableDoc } from "./types";

const BASE = import.meta.env.BASE_URL || "/";
const cache = new Map<string, Promise<unknown>>();

export function dataUrl(path: string): string {
  return `${BASE.replace(/\/$/, "")}/data/${path}`;
}

export function loadJson<T>(path: string): Promise<T> {
  if (!cache.has(path)) {
    const request = fetch(dataUrl(path), {
      cache: "no-store",
      headers: { Accept: "application/json" },
    }).then((response) => {
      if (!response.ok) {
        throw new Error(`Could not load ${path} (${response.status})`);
      }
      return response.json() as Promise<T>;
    });
    request.catch(() => cache.delete(path));
    cache.set(path, request);
  }
  return cache.get(path) as Promise<T>;
}

export interface AsyncState<T> {
  data: T | null;
  error: string | null;
  loading: boolean;
}

export function useJson<T>(path: string | null): AsyncState<T> {
  const [state, setState] = useState<AsyncState<T>>({ data: null, error: null, loading: Boolean(path) });

  useEffect(() => {
    if (!path) {
      setState({ data: null, error: null, loading: false });
      return;
    }
    let active = true;
    setState((previous) => ({ data: previous.data, error: null, loading: true }));
    loadJson<T>(path)
      .then((data) => {
        if (active) setState({ data, error: null, loading: false });
      })
      .catch((error: unknown) => {
        if (active) setState({ data: null, error: error instanceof Error ? error.message : String(error), loading: false });
      });
    return () => {
      active = false;
    };
  }, [path]);

  return state;
}

export function useJsonMany<T>(paths: string[]): AsyncState<T[]> {
  const key = paths.join("|");
  const [state, setState] = useState<AsyncState<T[]>>({ data: null, error: null, loading: paths.length > 0 });

  useEffect(() => {
    const list = key ? key.split("|") : [];
    if (!list.length) {
      setState({ data: [], error: null, loading: false });
      return;
    }
    let active = true;
    setState({ data: null, error: null, loading: true });
    Promise.all(list.map((path) => loadJson<T>(path)))
      .then((data) => {
        if (active) setState({ data, error: null, loading: false });
      })
      .catch((error: unknown) => {
        if (active) setState({ data: null, error: error instanceof Error ? error.message : String(error), loading: false });
      });
    return () => {
      active = false;
    };
  }, [key]);

  return state;
}

export function hydrate(table: TableDoc | undefined | null): Array<Record<string, unknown>> {
  if (!table || !table.columns.length) return [];
  return table.rows.map((row) => {
    const record: Record<string, unknown> = {};
    table.columns.forEach((column, index) => {
      record[column] = row[index];
    });
    return record;
  });
}

export async function loadFeatureShards(years: number[], selectedYear: string): Promise<FeatureShard[]> {
  const wanted = selectedYear === "All" ? years : [Number(selectedYear)];
  return Promise.all(wanted.map((year) => loadJson<FeatureShard>(`features/${year}.json`)));
}
