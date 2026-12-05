import { useId, useMemo, useState, type ReactNode } from "react";
import { cx } from "../lib/format";
import { Icon, type IconName } from "./icons";

export function PageHeader({
  eyebrow,
  title,
  subtitle,
  logo = false,
  icon,
  actions,
}: {
  eyebrow?: string;
  title: string;
  subtitle?: string;
  logo?: boolean;
  icon?: IconName;
  actions?: ReactNode;
}) {
  return (
    <header className="page-header">
      {logo ? <img src="/logo.png" alt="Fairway Oracle" className="page-logo" /> : null}
      {eyebrow ? <div className="eyebrow">{eyebrow}</div> : null}
      <div className="page-header-row">
        <div className="page-title-group">
          {icon ? (
            <span className="page-icon" aria-hidden>
              <Icon name={icon} size={23} />
            </span>
          ) : null}
          <div>
            <h1>{title}</h1>
            {subtitle ? <p className="page-subtitle">{subtitle}</p> : null}
          </div>
        </div>
        {actions ? <div className="page-actions">{actions}</div> : null}
      </div>
    </header>
  );
}

export function Section({
  title,
  description,
  actions,
  children,
  id,
  icon,
}: {
  title: string;
  description?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
  id?: string;
  icon?: IconName;
}) {
  return (
    <section className="section" id={id}>
      <div className="section-heading">
        <div>
          <div className="section-title-group">
            {icon ? (
              <span className="section-icon" aria-hidden>
                <Icon name={icon} size={16} />
              </span>
            ) : null}
            <h2>{title}</h2>
          </div>
          {description ? <div className="section-description">{description}</div> : null}
        </div>
        {actions ? <div className="section-actions">{actions}</div> : null}
      </div>
      {children}
    </section>
  );
}

export function Card({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cx("card", className)}>{children}</div>;
}

export function Metric({
  label,
  value,
  hint,
  tone = "default",
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: "default" | "positive" | "negative" | "accent";
}) {
  return (
    <div className={cx("metric", `metric-${tone}`)}>
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      {hint ? <div className="metric-hint">{hint}</div> : null}
    </div>
  );
}

export function Metrics({ children }: { children: ReactNode }) {
  return <div className="metrics">{children}</div>;
}

export function Caption({ children }: { children: ReactNode }) {
  return <p className="caption">{children}</p>;
}

export function InfoBox({
  children,
  tone = "info",
}: {
  children: ReactNode;
  tone?: "info" | "warning" | "error" | "success";
}) {
  const toneIcon: IconName = tone === "warning" ? "warning" : tone === "error" ? "error" : tone === "success" ? "success" : "info";
  return (
    <div className={cx("info-box", `info-${tone}`)}>
      <span className="info-icon" aria-hidden>
        <Icon name={toneIcon} size={17} />
      </span>
      <div>{children}</div>
    </div>
  );
}

export function Badge({ children, tone = "neutral" }: { children: ReactNode; tone?: "neutral" | "green" | "orange" | "navy" }) {
  return <span className={cx("badge", `badge-${tone}`)}>{children}</span>;
}

export function Loading({ label = "Loading data…" }: { label?: string }) {
  return (
    <div className="loading" role="status">
      <span className="spinner" />
      {label}
    </div>
  );
}

export function ErrorNote({ error, retry }: { error: string; retry?: () => void }) {
  return (
    <InfoBox tone="error">
      <strong>Could not load this section.</strong> {error}
      {retry ? (
        <button className="link-button" onClick={retry}>
          Retry
        </button>
      ) : null}
    </InfoBox>
  );
}

export function Tabs({ tabs, initial = 0 }: { tabs: Array<{ label: string; content: ReactNode }>; initial?: number }) {
  const [active, setActive] = useState(initial);
  const id = useId();
  return (
    <div className="tabs">
      <div className="tab-list" role="tablist">
        {tabs.map((tab, index) => (
          <button
            key={tab.label}
            role="tab"
            aria-selected={active === index}
            aria-controls={`${id}-${index}`}
            className={active === index ? "tab active" : "tab"}
            onClick={() => setActive(index)}
          >
            {tab.label}
          </button>
        ))}
      </div>
      {tabs.map((tab, index) => (
        <div key={tab.label} role="tabpanel" id={`${id}-${index}`} hidden={active !== index} className="tab-panel">
          {tab.content}
        </div>
      ))}
    </div>
  );
}

export function Expander({
  title,
  children,
  defaultOpen = false,
  badge,
}: {
  title: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
  badge?: ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className={cx("expander", open && "open")}>
      <button className="expander-toggle" onClick={() => setOpen((value) => !value)} aria-expanded={open}>
        <span className="chevron">
          <Icon name={open ? "chevronDown" : "chevronRight"} size={14} />
        </span>
        <span>{title}</span>
        {badge ? <span className="expander-badge">{badge}</span> : null}
      </button>
      {open ? <div className="expander-body">{children}</div> : null}
    </div>
  );
}

export interface TableColumn<T> {
  key: string;
  header: ReactNode;
  render: (row: T, index: number) => ReactNode;
  sortValue?: (row: T) => string | number | boolean | null | undefined;
  align?: "left" | "right" | "center";
  className?: string;
  headerClassName?: string;
}

export function DataTable<T>({
  rows,
  columns,
  initialSort,
  maxHeight,
  empty = "No rows to display.",
  rowKey,
  dense = false,
  footer,
}: {
  rows: T[];
  columns: Array<TableColumn<T>>;
  initialSort?: { key: string; direction: "asc" | "desc" };
  maxHeight?: number | string;
  empty?: ReactNode;
  rowKey?: (row: T, index: number) => string | number;
  dense?: boolean;
  footer?: ReactNode;
}) {
  const [sort, setSort] = useState(initialSort ?? null);
  const sorted = useMemo(() => {
    if (!sort) return rows;
    const column = columns.find((candidate) => candidate.key === sort.key);
    if (!column) return rows;
    const value = column.sortValue ?? ((row: T) => (row as Record<string, unknown>)[column.key] as string | number);
    return [...rows].sort((a, b) => {
      const left = value(a);
      const right = value(b);
      if (left === right) return 0;
      if (left === null || left === undefined) return 1;
      if (right === null || right === undefined) return -1;
      const comparison = typeof left === "number" && typeof right === "number" ? left - right : String(left).localeCompare(String(right));
      return sort.direction === "asc" ? comparison : -comparison;
    });
  }, [rows, columns, sort]);

  if (!rows.length) {
    return <div className="empty-table">{empty}</div>;
  }

  const toggleSort = (key: string) => {
    setSort((current) => {
      if (!current || current.key !== key) return { key, direction: "desc" };
      return { key, direction: current.direction === "desc" ? "asc" : "desc" };
    });
  };

  return (
    <div className="table-shell">
      <div className="table-wrap" style={{ maxHeight }}>
        <table className={cx("data-table", dense && "dense")}>
          <thead>
            <tr>
              {columns.map((column) => {
                const active = sort?.key === column.key;
                return (
                  <th
                    key={column.key}
                    className={cx(column.align && `align-${column.align}`, column.headerClassName)}
                    aria-sort={active ? (sort?.direction === "asc" ? "ascending" : "descending") : undefined}
                  >
                    <button className="sort-button" onClick={() => toggleSort(column.key)}>
                      {column.header}
                      <span className={cx("sort-arrow", active && "active")}>
                        <Icon name={active ? (sort?.direction === "asc" ? "arrowUp" : "arrowDown") : "arrowUpDown"} size={12} />
                      </span>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {sorted.map((row, index) => (
              <tr key={rowKey ? rowKey(row, index) : index}>
                {columns.map((column) => (
                  <td key={column.key} className={cx(column.align && `align-${column.align}`, column.className)}>
                    {column.render(row, index)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {footer ? <div className="table-footer">{footer}</div> : null}
    </div>
  );
}

export function Field({ label, hint, children, htmlFor }: { label: ReactNode; hint?: ReactNode; children: ReactNode; htmlFor?: string }) {
  return (
    <label className="field" htmlFor={htmlFor}>
      <span className="field-label">{label}</span>
      {children}
      {hint ? <span className="field-hint">{hint}</span> : null}
    </label>
  );
}

export function Select({
  value,
  onChange,
  options,
  id,
  ariaLabel,
}: {
  value: string;
  onChange: (value: string) => void;
  options: Array<{ value: string; label: string; disabled?: boolean }>;
  id?: string;
  ariaLabel?: string;
}) {
  return (
    <select id={id} className="control" value={value} onChange={(event) => onChange(event.target.value)} aria-label={ariaLabel}>
      {options.map((option) => (
        <option key={option.value} value={option.value} disabled={option.disabled}>
          {option.label}
        </option>
      ))}
    </select>
  );
}

export function Slider({
  value,
  min,
  max,
  step,
  onChange,
  label,
}: {
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  label: string;
}) {
  return (
    <div className="slider-control">
      <div className="slider-label">
        <span>{label}</span>
        <strong>{value}</strong>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(event) => onChange(Number(event.target.value))} />
      <div className="slider-range">
        <span>{min}</span>
        <span>{max}</span>
      </div>
    </div>
  );
}

export function RadioGroup<T extends string>({
  value,
  onChange,
  options,
  label,
}: {
  value: T;
  onChange: (value: T) => void;
  options: Array<{ value: T; label: string }>;
  label: string;
}) {
  return (
    <fieldset className="radio-group">
      <legend>{label}</legend>
      {options.map((option) => (
        <label key={option.value} className={cx("radio-option", value === option.value && "selected")}>
          <input type="radio" name={label} value={option.value} checked={value === option.value} onChange={() => onChange(option.value)} />
          <span>{option.label}</span>
        </label>
      ))}
    </fieldset>
  );
}

export function NumberInput({
  label,
  value,
  onChange,
  min,
  max,
  step,
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
}) {
  return (
    <Field label={label}>
      <input
        className="control"
        type="number"
        value={Number.isFinite(value) ? value : ""}
        min={min}
        max={max}
        step={step}
        onChange={(event) => onChange(Number(event.target.value))}
      />
    </Field>
  );
}

export function TextInput({ label, value, onChange, placeholder }: { label: string; value: string; onChange: (value: string) => void; placeholder?: string }) {
  return (
    <Field label={label}>
      <input className="control" type="text" value={value} placeholder={placeholder} onChange={(event) => onChange(event.target.value)} />
    </Field>
  );
}

export function Checkbox({ label, checked, onChange }: { label: string; checked: boolean; onChange: (checked: boolean) => void }) {
  return (
    <label className="checkbox">
      <input type="checkbox" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span>{label}</span>
    </label>
  );
}

export function Button({
  children,
  onClick,
  variant = "primary",
  type = "button",
  disabled,
  title,
}: {
  children: ReactNode;
  onClick?: () => void;
  variant?: "primary" | "secondary" | "ghost";
  type?: "button" | "submit";
  disabled?: boolean;
  title?: string;
}) {
  return (
    <button className={cx("button", `button-${variant}`)} onClick={onClick} type={type} disabled={disabled} title={title}>
      {children}
    </button>
  );
}

export function KeyValueList({ items }: { items: Array<{ label: string; value: ReactNode }> }) {
  return (
    <dl className="key-value-list">
      {items.map((item) => (
        <div key={item.label}>
          <dt>{item.label}</dt>
          <dd>{item.value}</dd>
        </div>
      ))}
    </dl>
  );
}
