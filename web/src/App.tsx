import { Suspense, lazy, useEffect } from "react";
import { BrowserRouter, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Layout } from "./components/Layout";

const PredictionsPage = lazy(() => import("./pages/PredictionsPage").then((module) => ({ default: module.PredictionsPage })));
const LivePage = lazy(() => import("./pages/LivePage").then((module) => ({ default: module.LivePage })));
const PlayerCoursePage = lazy(() => import("./pages/PlayerCoursePage").then((module) => ({ default: module.PlayerCoursePage })));
const FeaturesPage = lazy(() => import("./pages/FeaturesPage").then((module) => ({ default: module.FeaturesPage })));
const DataDictionaryPage = lazy(() => import("./pages/DataDictionaryPage").then((module) => ({ default: module.DataDictionaryPage })));
const PerformancePage = lazy(() => import("./pages/PerformancePage").then((module) => ({ default: module.PerformancePage })));

function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "instant" as ScrollBehavior });
  }, [pathname]);
  return null;
}

function RouteFallback() {
  return (
    <div className="route-loading" role="status">
      <span className="spinner" />
      Loading view…
    </div>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <ScrollToTop />
      <Suspense fallback={<RouteFallback />}>
        <Routes>
          <Route element={<Layout />}>
            <Route index element={<PredictionsPage />} />
            <Route path="live" element={<LivePage />} />
            <Route path="analytics" element={<PlayerCoursePage />} />
            <Route path="features" element={<FeaturesPage />} />
            <Route path="dictionary" element={<DataDictionaryPage />} />
            <Route path="performance" element={<PerformancePage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}
