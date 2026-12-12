import { createContext, useContext, useState, useEffect, useMemo, useCallback, useRef, ReactNode, Dispatch, SetStateAction } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import {
  UnifiedDataset,
  UnifiedImage,
  ScanOptions,
  DatasetHealthReport,
  QualityAnalysisReport,
} from '../types/dataset';

interface ScanProgress {
  current: number;
  total: number;
  stage: string;
}

interface DatasetStats {
  totalImages: number;
  totalAnnotations: number;
  totalClasses: number;
  avgAnnotationsPerImage: number;
}

interface QualityConfig {
  hammingThreshold: number;
  blurThreshold: number;
}

type QualityTab = 'duplicates' | 'blurry';

interface DatasetContextType {
  dataset: UnifiedDataset | null;
  images: UnifiedImage[];
  stats: DatasetStats;
  loading: boolean;
  error: string | null;
  progress: ScanProgress | null;
  healthReport: DatasetHealthReport | null;
  setHealthReport: Dispatch<SetStateAction<DatasetHealthReport | null>>;
  qualityReport: QualityAnalysisReport | null;
  setQualityReport: Dispatch<SetStateAction<QualityAnalysisReport | null>>;
  qualityConfig: QualityConfig;
  setQualityConfig: Dispatch<SetStateAction<QualityConfig>>;
  qualityTab: QualityTab;
  setQualityTab: Dispatch<SetStateAction<QualityTab>>;
  scanWorkspace: (path: string, options?: ScanOptions) => Promise<void>;
  clearDataset: () => void;
  setDataset: (ds: UnifiedDataset | null) => void;
}

const DatasetContext = createContext<DatasetContextType | undefined>(undefined);

function pruneQualityReport(
  report: QualityAnalysisReport,
  nextDataset: UnifiedDataset
): QualityAnalysisReport {
  const activeIds = new Set(nextDataset.images.map((img) => img.id));
  const nextClusters = report.nearDuplicateClusters
    .map((cluster) => {
      const remainingPairs = cluster.duplicateImageIds
        .map((id, idx) => ({ id, name: cluster.duplicateFileNames[idx] ?? '' }))
        .filter((pair) => activeIds.has(pair.id));

      if (!activeIds.has(cluster.keepImageId)) {
        if (remainingPairs.length < 2) {
          return null;
        }
        const [newKeep, ...rest] = remainingPairs;
        return {
          ...cluster,
          keepImageId: newKeep.id,
          keepFileName: newKeep.name,
          duplicateImageIds: rest.map((p) => p.id),
          duplicateFileNames: rest.map((p) => p.name),
        };
      }

      if (remainingPairs.length === 0) {
        return null;
      }

      return {
        ...cluster,
        duplicateImageIds: remainingPairs.map((p) => p.id),
        duplicateFileNames: remainingPairs.map((p) => p.name),
      };
    })
    .filter((cluster): cluster is NonNullable<typeof cluster> => cluster !== null);

  const nextDuplicateCount = nextClusters.reduce(
    (sum, cluster) => sum + cluster.duplicateImageIds.length,
    0
  );
  const nextBlurryItems = report.blurryItems.filter((item) => activeIds.has(item.imageId));

  return {
    ...report,
    nearDuplicateClusters: nextClusters,
    nearDuplicateCount: nextDuplicateCount,
    blurryItems: nextBlurryItems,
  };
}

export function DatasetProvider({ children }: { children: ReactNode }) {
  const [dataset, setDatasetState] = useState<UnifiedDataset | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<ScanProgress | null>(null);
  const [healthReport, setHealthReport] = useState<DatasetHealthReport | null>(null);
  const [qualityReport, setQualityReport] = useState<QualityAnalysisReport | null>(null);
  const [qualityConfig, setQualityConfig] = useState<QualityConfig>({
    hammingThreshold: 6,
    blurThreshold: 60,
  });
  const [qualityTab, setQualityTab] = useState<QualityTab>('duplicates');
  const datasetRef = useRef<UnifiedDataset | null>(null);
  const scanningRef = useRef(false);
  const activePathRef = useRef<string | null>(null);
  const scanSeqRef = useRef(0);

  const setDataset = useCallback((nextDs: UnifiedDataset | null) => {
    const prevDs = datasetRef.current;
    datasetRef.current = nextDs;
    setDatasetState(nextDs);

    if (nextDs === null) {
      setHealthReport(null);
      setQualityReport(null);
      return;
    }

    if (prevDs && prevDs.info.path !== nextDs.info.path) {
      setHealthReport(null);
      setQualityReport(null);
      return;
    }

    setQualityReport((prev) => (prev ? pruneQualityReport(prev, nextDs) : null));
  }, []);

  useEffect(() => {
    let unlisten: (() => void) | null = null;
    let disposed = false;
    listen<ScanProgress>('scan-progress', (event) => {
      setProgress(event.payload);
    }).then(fn => {
      if (disposed) {
        fn();
      } else {
        unlisten = fn;
      }
    });
    return () => {
      disposed = true;
      if (unlisten) unlisten();
    };
  }, []);

  const scanWorkspace = useCallback(async (path: string, options?: ScanOptions) => {
    if (scanningRef.current && activePathRef.current === path) return;
    if (scanningRef.current && activePathRef.current !== path) {
      invoke('cancel_scan').catch(() => {});
    }
    if (datasetRef.current?.info.path !== path) {
      setHealthReport(null);
      setQualityReport(null);
    }
    const seq = ++scanSeqRef.current;
    scanningRef.current = true;
    activePathRef.current = path;
    setLoading(true);
    setError(null);
    setProgress(null);
    try {
      const result = await invoke<UnifiedDataset>('scan_workspace', { path, options });
      if (seq === scanSeqRef.current) {
        setDataset(result);
      }
    } catch (e) {
      if (seq === scanSeqRef.current) {
        setError(typeof e === 'string' ? e : (e as any)?.message ?? String(e));
        setDataset(null);
      }
    } finally {
      if (seq === scanSeqRef.current) {
        scanningRef.current = false;
        activePathRef.current = null;
        setLoading(false);
        setProgress(null);
      }
    }
  }, [setDataset]);

  const clearDataset = useCallback(() => {
    setDataset(null);
    setError(null);
    setProgress(null);
  }, [setDataset]);

  const images = useMemo(() => dataset?.images ?? [], [dataset]);

  const stats: DatasetStats = useMemo(() => {
    const totalImages = dataset?.images?.length ?? 0;
    const totalAnnotations =
      dataset?.info?.total_annotations ??
      dataset?.images?.reduce((sum, img) => sum + img.annotations.length, 0) ??
      0;
    return {
      totalImages,
      totalAnnotations,
      totalClasses: dataset?.categories?.length ?? 0,
      avgAnnotationsPerImage: totalImages > 0 ? totalAnnotations / totalImages : 0,
    };
  }, [dataset]);

  return (
    <DatasetContext.Provider value={{
      dataset,
      images,
      stats,
      loading,
      error,
      progress,
      healthReport,
      setHealthReport,
      qualityReport,
      setQualityReport,
      qualityConfig,
      setQualityConfig,
      qualityTab,
      setQualityTab,
      scanWorkspace,
      clearDataset,
      setDataset,
    }}>
      {children}
    </DatasetContext.Provider>
  );
}

export function useDataset() {
  const context = useContext(DatasetContext);
  if (!context) {
    throw new Error('useDataset must be used within a DatasetProvider');
  }
  return context;
}
