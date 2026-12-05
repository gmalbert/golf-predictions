import { describe, expect, it } from "vitest";
import {
  computeCourseFitScore,
  coverageReport,
  eachWayExpectedValue,
  findLongshotValue,
  h2hWinProbability,
  normalizeWithinField,
  pick6Recommendation,
  rankFieldByCourseFit,
} from "./stats";

describe("course fit", () => {
  it("matches the documented equal-weight score", () => {
    expect(computeCourseFitScore({ sg_ott: 1, sg_app: 1, sg_arg: 1, sg_putt: 1 }, "Unknown")).toBe(1);
  });

  it("ranks the stronger player first", () => {
    const rows = rankFieldByCourseFit(
      [
        { name: "A", sg_ott: 2, sg_app: 2, sg_arg: 2, sg_putt: 2 },
        { name: "B", sg_ott: 0, sg_app: 0, sg_arg: 0, sg_putt: 0 },
      ],
      "Augusta National",
    );
    expect(rows[0].name).toBe("A");
  });
});

describe("betting calculators", () => {
  it("marks a poor each-way price as PASS", () => {
    expect(eachWayExpectedValue(0.01, 0.1, 10).recommendation).toBe("PASS");
  });

  it("marks a strong pick-6 under as UNDER", () => {
    expect(pick6Recommendation(10, 4, 1).recommendation).toBe("UNDER");
  });

  it("makes the stronger course fit the head-to-head favourite", () => {
    const rows = [
      { name: "A", sg_total: 2, sg_ott: 1, sg_app: 1, sg_arg: 1, sg_putt: 1 },
      { name: "B", sg_total: 0, sg_ott: 0, sg_app: 0, sg_arg: 0, sg_putt: 0 },
    ];
    expect(h2hWinProbability("A", "B", rows, "Unknown").p_a_wins).toBeGreaterThan(0.5);
  });
});

describe("coverage and longshots", () => {
  it("requires actionable forecast columns", () => {
    expect(coverageReport([]).status.startsWith("NO_BET")).toBe(true);
    expect(coverageReport([{ player: "A", win_probability: 0.2 }]).status.startsWith("NO_BET")).toBe(true);
  });

  it("normalizes zero fields uniformly", () => {
    expect(normalizeWithinField([0, 0])).toEqual([0.5, 0.5]);
  });

  it("finds positive longshot expected value", () => {
    const rows = findLongshotValue([
      { name: "Longshot", dk_odds: 8000, win_probability: 0.05 },
      { name: "Short", dk_odds: 200, win_probability: 0.5 },
    ]);
    expect(rows).toHaveLength(1);
    expect(rows[0].name).toBe("Longshot");
    expect(rows[0].ev).toBeGreaterThan(0);
  });
});
