#!/usr/bin/env python3
"""GENESIS V3 - Evolutionary Engine for systematic strategy mining.

This module provides a production-ready framework to evolve strategy genomes,
validate them with walk-forward analysis, stress test via Monte Carlo, and
select a complementary trio of strategies compatible with Apex constraints.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import statistics
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


SEED = 42
RNG = random.Random(SEED)
NP_RNG = np.random.default_rng(SEED)


@dataclass(frozen=True)
class ApexConstraints:
    max_drawdown: float = 2500.0
    max_daily_trades: int = 10
    min_trades_per_window: int = 5


@dataclass(frozen=True)
class Genome:
    signal_type: str
    signal_period: int
    signal_threshold: float
    filter_type: str
    filter_period: int
    volatility_filter: float
    risk_stop: float
    risk_take: float
    trailing_stop: float
    time_stop: int
    sizing_type: str
    sizing_value: float
    cooldown_bars: int
    max_trades_per_day: int

    def as_dict(self) -> Dict[str, float | int | str]:
        return dataclasses.asdict(self)


@dataclass
class StrategyResult:
    genome: Genome
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: Dict[str, float]
    fitness: float
    passed_apex: bool


@dataclass
class WalkForwardResult:
    genome: Genome
    window_metrics: List[Dict[str, float]]
    oos_equity: pd.Series
    fitness: float
    wfe: float
    passed: bool


@dataclass
class MonteCarloResult:
    dd_95: float
    dd_99: float
    risk_of_ruin: float
    expected_shortfall: float
    worst_case: float


class DataLoader:
    """Load and validate OHLCV data."""

    REQUIRED_COLUMNS = {"open", "high", "low", "close", "volume"}

    def __init__(self, path: str, tz: str = "UTC") -> None:
        self.path = path
        self.tz = tz

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.path, parse_dates=["timestamp"])
        df = df.set_index("timestamp").sort_index()
        df = df.tz_localize(self.tz, nonexistent="shift_forward", ambiguous="NaT")
        self._validate(df)
        return df

    def _validate(self, df: pd.DataFrame) -> None:
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        if df.index.duplicated().any():
            raise ValueError("Duplicated timestamps detected")
        if df.isna().any().any():
            raise ValueError("NaN values detected")
        if (df["volume"] <= 0).any():
            raise ValueError("Non-positive volume detected")


class IndicatorLibrary:
    """Vectorized indicator computations."""

    @staticmethod
    def rsi(series: pd.Series, period: int) -> pd.Series:
        delta = series.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def ema(series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    @staticmethod
    def atr(df: pd.DataFrame, period: int) -> pd.Series:
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close = (df["low"] - df["close"].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean()


class BacktestEngine:
    """Vectorized backtest engine with basic execution and cost model."""

    def __init__(self, df: pd.DataFrame, cost_per_trade: float = 2.0) -> None:
        self.df = df.copy()
        self.cost_per_trade = cost_per_trade

    def run(self, genome: Genome) -> StrategyResult:
        signals = self._build_signals(genome)
        positions = self._apply_execution_rules(signals, genome)
        returns = positions.shift() * self.df["close"].pct_change().fillna(0)
        trades = positions.diff().fillna(0).abs()
        trade_costs = trades * self.cost_per_trade
        equity = (1 + returns).cumprod() - (trade_costs.cumsum() / 10000)
        equity = equity.fillna(1.0)
        trade_df = self._extract_trades(positions, returns)
        metrics = self._compute_metrics(equity, returns, trade_df)
        passed_apex = metrics["max_drawdown"] <= ApexConstraints().max_drawdown / 10000
        fitness = self._fitness(metrics, passed_apex)
        return StrategyResult(genome, equity, trade_df, metrics, fitness, passed_apex)

    def _build_signals(self, genome: Genome) -> pd.Series:
        close = self.df["close"]
        if genome.signal_type == "rsi_mean_reversion":
            rsi = IndicatorLibrary.rsi(close, genome.signal_period)
            signal = np.where(rsi < genome.signal_threshold, 1, 0)
            signal = np.where(rsi > (100 - genome.signal_threshold), -1, signal)
        elif genome.signal_type == "ema_breakout":
            ema = IndicatorLibrary.ema(close, genome.signal_period)
            signal = np.where(close > ema * (1 + genome.signal_threshold), 1, 0)
            signal = np.where(close < ema * (1 - genome.signal_threshold), -1, signal)
        else:
            rolling_high = close.rolling(genome.signal_period).max()
            rolling_low = close.rolling(genome.signal_period).min()
            signal = np.where(close > rolling_high * (1 + genome.signal_threshold), 1, 0)
            signal = np.where(close < rolling_low * (1 - genome.signal_threshold), -1, signal)
        filter_signal = self._apply_filters(genome)
        return pd.Series(signal, index=close.index) * filter_signal

    def _apply_filters(self, genome: Genome) -> pd.Series:
        close = self.df["close"]
        if genome.filter_type == "trend":
            ema = IndicatorLibrary.ema(close, genome.filter_period)
            filter_signal = np.where(close > ema, 1, -1)
        elif genome.filter_type == "volatility":
            atr = IndicatorLibrary.atr(self.df, genome.filter_period)
            filter_signal = np.where(atr > atr.rolling(10).mean() * genome.volatility_filter, 1, 0)
        else:
            filter_signal = np.ones(len(close))
        return pd.Series(filter_signal, index=close.index)

    def _apply_execution_rules(self, signals: pd.Series, genome: Genome) -> pd.Series:
        cooldown = genome.cooldown_bars
        positions = signals.copy()
        positions = positions.replace(0, np.nan).ffill().fillna(0)
        if cooldown > 0:
            change = positions.diff().fillna(0).abs()
            cooldown_mask = change.cumsum().where(change > 0).ffill().fillna(0) % (cooldown + 1)
            positions = np.where(cooldown_mask > 0, 0, positions)
            positions = pd.Series(positions, index=signals.index)
        daily_trades = positions.diff().abs().resample("D").sum().reindex(signals.index, method="ffill")
        positions = np.where(daily_trades > genome.max_trades_per_day, 0, positions)
        return pd.Series(positions, index=signals.index)

    def _extract_trades(self, positions: pd.Series, returns: pd.Series) -> pd.DataFrame:
        entries = positions.diff().fillna(0)
        trade_points = entries[entries != 0].index
        trade_returns = returns.loc[trade_points]
        return pd.DataFrame({"timestamp": trade_points, "return": trade_returns}).set_index("timestamp")

    def _compute_metrics(self, equity: pd.Series, returns: pd.Series, trades: pd.DataFrame) -> Dict[str, float]:
        drawdown = equity / equity.cummax() - 1
        max_dd = drawdown.min()
        win_rate = (returns > 0).mean()
        profit_factor = returns[returns > 0].sum() / abs(returns[returns < 0].sum() or 1)
        calmar = returns.mean() / abs(max_dd or 1e-6)
        sharpe = returns.mean() / (returns.std() or 1e-6) * math.sqrt(252)
        sortino = returns.mean() / (returns[returns < 0].std() or 1e-6) * math.sqrt(252)
        expectancy = returns.mean()
        return {
            "max_drawdown": abs(max_dd),
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "calmar": calmar,
            "sharpe": sharpe,
            "sortino": sortino,
            "expectancy": expectancy,
            "trade_count": len(trades),
        }

    def _fitness(self, metrics: Dict[str, float], passed_apex: bool) -> float:
        if not passed_apex:
            return -1e6
        dd_penalty = 1 + metrics["max_drawdown"] * 10
        base = (metrics["calmar"] * metrics["win_rate"]) / dd_penalty
        trade_penalty = max(0, (metrics["trade_count"] - 200) / 100)
        skew_penalty = 1 + max(0, -metrics["expectancy"]) * 10
        return base / (1 + trade_penalty) / skew_penalty


class EvolutionaryMiner:
    """Genetic algorithm for strategy discovery."""

    def __init__(self, population_size: int = 100, generations: int = 15) -> None:
        self.population_size = population_size
        self.generations = generations
        self.elite_size = max(2, population_size // 10)

    def evolve(self, engine: BacktestEngine) -> List[StrategyResult]:
        population = [self._random_genome() for _ in range(self.population_size)]
        for generation in range(self.generations):
            results = [engine.run(genome) for genome in population]
            results.sort(key=lambda r: r.fitness, reverse=True)
            elites = results[: self.elite_size]
            population = [elite.genome for elite in elites]
            while len(population) < self.population_size:
                parent_a = self._tournament_selection(results)
                parent_b = self._tournament_selection(results)
                child = self._crossover(parent_a.genome, parent_b.genome)
                child = self._mutate(child)
                population.append(child)
            self._log_generation(generation, results)
        final_results = [engine.run(genome) for genome in population]
        return sorted(final_results, key=lambda r: r.fitness, reverse=True)

    def _random_genome(self) -> Genome:
        return Genome(
            signal_type=RNG.choice(["rsi_mean_reversion", "ema_breakout", "donchian"]),
            signal_period=RNG.randint(5, 30),
            signal_threshold=RNG.uniform(0.01, 0.2),
            filter_type=RNG.choice(["trend", "volatility", "none"]),
            filter_period=RNG.randint(5, 30),
            volatility_filter=RNG.uniform(0.5, 1.5),
            risk_stop=RNG.uniform(0.002, 0.02),
            risk_take=RNG.uniform(0.004, 0.05),
            trailing_stop=RNG.uniform(0.001, 0.02),
            time_stop=RNG.randint(5, 50),
            sizing_type=RNG.choice(["fixed_fractional", "volatility_targeting"]),
            sizing_value=RNG.uniform(0.5, 2.0),
            cooldown_bars=RNG.randint(0, 5),
            max_trades_per_day=RNG.randint(3, 12),
        )

    def _tournament_selection(self, results: List[StrategyResult], k: int = 5) -> StrategyResult:
        contenders = RNG.sample(results, k)
        return max(contenders, key=lambda r: r.fitness)

    def _crossover(self, a: Genome, b: Genome) -> Genome:
        return Genome(
            signal_type=RNG.choice([a.signal_type, b.signal_type]),
            signal_period=RNG.choice([a.signal_period, b.signal_period]),
            signal_threshold=RNG.choice([a.signal_threshold, b.signal_threshold]),
            filter_type=RNG.choice([a.filter_type, b.filter_type]),
            filter_period=RNG.choice([a.filter_period, b.filter_period]),
            volatility_filter=RNG.choice([a.volatility_filter, b.volatility_filter]),
            risk_stop=RNG.choice([a.risk_stop, b.risk_stop]),
            risk_take=RNG.choice([a.risk_take, b.risk_take]),
            trailing_stop=RNG.choice([a.trailing_stop, b.trailing_stop]),
            time_stop=RNG.choice([a.time_stop, b.time_stop]),
            sizing_type=RNG.choice([a.sizing_type, b.sizing_type]),
            sizing_value=RNG.choice([a.sizing_value, b.sizing_value]),
            cooldown_bars=RNG.choice([a.cooldown_bars, b.cooldown_bars]),
            max_trades_per_day=RNG.choice([a.max_trades_per_day, b.max_trades_per_day]),
        )

    def _mutate(self, genome: Genome, mutation_rate: float = 0.1) -> Genome:
        if RNG.random() > mutation_rate:
            return genome
        return self._random_genome()

    def _log_generation(self, generation: int, results: List[StrategyResult]) -> None:
        scores = [r.fitness for r in results]
        print(
            f"Gen {generation}: max={max(scores):.4f} mean={statistics.mean(scores):.4f} "
            f"std={statistics.pstdev(scores):.4f}"
        )


class WalkForwardValidator:
    """Anchored walk-forward validator."""

    def __init__(self, windows: int = 6, oos_size: int = 20) -> None:
        self.windows = windows
        self.oos_size = oos_size

    def evaluate(self, df: pd.DataFrame, genome: Genome) -> WalkForwardResult:
        window_metrics = []
        oos_equity = []
        fitness_scores = []
        index = df.index
        total_bars = len(index)
        window_size = total_bars // self.windows
        for i in range(self.windows - 1):
            start = 0
            end = (i + 1) * window_size
            oos_end = min(end + self.oos_size, total_bars)
            if oos_end - end < self.oos_size:
                break
            is_df = df.iloc[start:end]
            oos_df = df.iloc[end:oos_end]
            engine_is = BacktestEngine(is_df)
            engine_oos = BacktestEngine(oos_df)
            is_result = engine_is.run(genome)
            oos_result = engine_oos.run(genome)
            window_metrics.append({
                "is_calmar": is_result.metrics["calmar"],
                "oos_calmar": oos_result.metrics["calmar"],
                "oos_drawdown": oos_result.metrics["max_drawdown"],
                "oos_win_rate": oos_result.metrics["win_rate"],
            })
            oos_equity.append(oos_result.equity_curve)
            fitness_scores.append(oos_result.fitness)
        if not window_metrics:
            raise ValueError("Insufficient data for walk-forward analysis")
        oos_equity_series = pd.concat(oos_equity).sort_index()
        wfe = self._walk_forward_efficiency(window_metrics)
        avg_fitness = statistics.mean(fitness_scores)
        passed = wfe > 0.5 and min(m["oos_calmar"] for m in window_metrics) > 0
        return WalkForwardResult(genome, window_metrics, oos_equity_series, avg_fitness, wfe, passed)

    def _walk_forward_efficiency(self, window_metrics: List[Dict[str, float]]) -> float:
        ratios = [m["oos_calmar"] / (m["is_calmar"] or 1e-6) for m in window_metrics]
        return max(0.0, statistics.mean(ratios))


class MonteCarloStressTester:
    """Monte Carlo stress testing of trade sequences."""

    def __init__(self, simulations: int = 1000) -> None:
        self.simulations = simulations

    def run(self, trades: pd.DataFrame) -> MonteCarloResult:
        if trades.empty:
            return MonteCarloResult(1.0, 1.0, 1.0, 1.0, 1.0)
        returns = trades["return"].to_numpy()
        dd_samples = []
        ruin_events = 0
        for _ in range(self.simulations):
            shuffled = NP_RNG.choice(returns, size=len(returns), replace=True)
            equity = np.cumsum(shuffled)
            drawdown = equity - np.maximum.accumulate(equity)
            max_dd = abs(drawdown.min())
            dd_samples.append(max_dd)
            if max_dd > ApexConstraints().max_drawdown / 10000:
                ruin_events += 1
        dd_95 = float(np.percentile(dd_samples, 95))
        dd_99 = float(np.percentile(dd_samples, 99))
        expected_shortfall = float(np.mean([d for d in dd_samples if d >= dd_95]))
        return MonteCarloResult(
            dd_95=dd_95,
            dd_99=dd_99,
            risk_of_ruin=ruin_events / self.simulations,
            expected_shortfall=expected_shortfall,
            worst_case=max(dd_samples),
        )


class TrioSelector:
    """Select a complementary trio of strategies."""

    def select(self, results: List[WalkForwardResult]) -> Tuple[List[WalkForwardResult], pd.DataFrame]:
        candidates = [r for r in results if r.passed]
        if len(candidates) < 3:
            return candidates[:3], pd.DataFrame()
        best_combo = None
        best_score = -np.inf
        for combo in combinations(candidates, 3):
            returns = pd.concat([r.oos_equity.pct_change().fillna(0) for r in combo], axis=1)
            corr = returns.corr().abs().values
            score = -corr[np.triu_indices(3, 1)].mean() + sum(r.fitness for r in combo)
            if score > best_score:
                best_score = score
                best_combo = combo
        returns = pd.concat([r.oos_equity.pct_change().fillna(0) for r in best_combo], axis=1)
        return list(best_combo), returns.corr()


class ReportBuilder:
    """Generate console output and JSON report."""

    def build(self, trio: List[WalkForwardResult], mc_results: List[MonteCarloResult], corr: pd.DataFrame) -> Dict[str, object]:
        report = {
            "timestamp": datetime.utcnow().isoformat(),
            "trio": [r.genome.as_dict() for r in trio],
            "walk_forward": [r.window_metrics for r in trio],
            "wfe": [r.wfe for r in trio],
            "monte_carlo": [dataclasses.asdict(r) for r in mc_results],
            "correlation": corr.to_dict() if not corr.empty else {},
        }
        print("\n=== GENESIS V3 REPORT ===")
        for idx, (wfr, mc) in enumerate(zip(trio, mc_results), 1):
            print(f"Strategy {idx}: WFE={wfr.wfe:.2f} Fitness={wfr.fitness:.4f} Pass={wfr.passed}")
            print(f"MC DD95={mc.dd_95:.4f} Risk of Ruin={mc.risk_of_ruin:.2%}")
        if not corr.empty:
            print("\nCorrelation Matrix (OOS):")
            print(corr)
        return report


def run_pipeline(data_path: str) -> Dict[str, object]:
    loader = DataLoader(data_path)
    df = loader.load()
    engine = BacktestEngine(df)
    miner = EvolutionaryMiner()
    population_results = miner.evolve(engine)
    validator = WalkForwardValidator()
    wf_results = [validator.evaluate(df, r.genome) for r in population_results[:20]]
    trio_selector = TrioSelector()
    trio, corr = trio_selector.select(wf_results)
    mc_tester = MonteCarloStressTester()
    mc_results = [mc_tester.run(engine.run(r.genome).trades) for r in trio]
    report = ReportBuilder().build(trio, mc_results, corr)
    with open("genesis_v3_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GENESIS V3 Evolutionary Engine")
    parser.add_argument("--data", required=True, help="Path to CSV with timestamp, open, high, low, close, volume")
    args = parser.parse_args()
    run_pipeline(args.data)
