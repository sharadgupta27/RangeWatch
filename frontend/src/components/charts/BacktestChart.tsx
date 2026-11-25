import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import type { BacktestPolicy } from '@/api/types'

export type BacktestMetric = 'new_cell_detection_rate' | 'cbi' | 'auc' | 'sensitivity'

export const BACKTEST_METRIC_LABEL: Record<BacktestMetric, string> = {
  new_cell_detection_rate: 'New-cell detection',
  cbi: 'CBI',
  auc: 'AUC',
  sensitivity: 'Sensitivity',
}

const POLICY_COLOR: Record<BacktestPolicy['policy'], string> = {
  static: 'var(--sev-suitability)',
  fixed: 'var(--sev-spread)',
  trigger: 'var(--sev-analogy)',
}

/** One row per cutoff, one column per policy: the metric on the records up to the next cutoff. */
export function backtestSeries(
  policies: BacktestPolicy[],
  metric: BacktestMetric,
): Array<Record<string, number | null>> {
  const cutoffs = [...new Set(policies.flatMap((p) => p.steps.map((s) => s.cutoff)))].sort()
  return cutoffs.map((cutoff) => {
    const row: Record<string, number | null> = { cutoff }
    for (const p of policies) {
      const step = p.steps.find((s) => s.cutoff === cutoff)
      row[p.policy] = step?.next?.[metric] ?? null
    }
    return row
  })
}

/** Forecast skill of each update policy after every cutoff (next window). */
export function BacktestChart({
  policies,
  metric,
}: {
  policies: BacktestPolicy[]
  metric: BacktestMetric
}) {
  const data = backtestSeries(policies, metric)
  return (
    <ResponsiveContainer width="100%" height={220}>
      <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -18 }}>
        <CartesianGrid vertical={false} stroke="var(--border)" />
        <XAxis
          dataKey="cutoff"
          tickLine={false}
          axisLine={false}
          tick={{ fontSize: 11, fill: 'var(--muted-foreground)' }}
        />
        <YAxis
          domain={metric === 'cbi' ? [-1, 1] : [0, 1]}
          tickLine={false}
          axisLine={false}
          tick={{ fontSize: 11, fill: 'var(--muted-foreground)' }}
        />
        <Tooltip
          contentStyle={{
            background: 'var(--popover)',
            border: '1px solid var(--border)',
            borderRadius: 8,
            fontSize: 12,
          }}
          labelFormatter={(c) => `As of ${String(c)}`}
          formatter={(v) => (v == null ? '–' : Number(v).toFixed(3))}
        />
        <Legend iconType="circle" iconSize={8} wrapperStyle={{ fontSize: 11 }} />
        {policies.map((p) => (
          <Line
            key={p.policy}
            type="monotone"
            dataKey={p.policy}
            stroke={POLICY_COLOR[p.policy]}
            strokeWidth={2}
            dot={{ r: 3 }}
            connectNulls={false}
            isAnimationActive={false}
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  )
}
