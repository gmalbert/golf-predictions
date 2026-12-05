import {
  Activity,
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  BarChart3,
  BrainCircuit,
  Calculator,
  CalendarDays,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  CircleDollarSign,
  CloudSun,
  Compass,
  Flag,
  Gauge,
  History,
  Info,
  LineChart,
  ListChecks,
  MapPin,
  Menu,
  Scale,
  Search,
  ShieldCheck,
  Target,
  TrendingUp,
  Trophy,
  UserRound,
  Wallet,
  X,
  XCircle,
  Zap,
  type LucideIcon,
  type LucideProps,
} from "lucide-react";

export type IconName =
  | "predictions"
  | "live"
  | "player"
  | "performance"
  | "target"
  | "trophy"
  | "activity"
  | "gauge"
  | "brain"
  | "history"
  | "calendar"
  | "trending"
  | "dollar"
  | "compass"
  | "wallet"
  | "scale"
  | "info"
  | "warning"
  | "success"
  | "error"
  | "menu"
  | "close"
  | "chevronDown"
  | "chevronRight"
  | "arrowUp"
  | "arrowDown"
  | "arrowUpDown"
  | "zap"
  | "cloud"
  | "calculator"
  | "search"
  | "shield"
  | "list"
  | "flag"
  | "map"
  | "chart"
  | "user";

const ICONS: Record<IconName, LucideIcon> = {
  predictions: Trophy,
  live: Activity,
  player: UserRound,
  performance: LineChart,
  target: Target,
  trophy: Trophy,
  activity: Activity,
  gauge: Gauge,
  brain: BrainCircuit,
  history: History,
  calendar: CalendarDays,
  trending: TrendingUp,
  dollar: CircleDollarSign,
  compass: Compass,
  wallet: Wallet,
  scale: Scale,
  info: Info,
  warning: AlertTriangle,
  success: CheckCircle2,
  error: XCircle,
  menu: Menu,
  close: X,
  chevronDown: ChevronDown,
  chevronRight: ChevronRight,
  arrowUp: ArrowUp,
  arrowDown: ArrowDown,
  arrowUpDown: ArrowUpDown,
  zap: Zap,
  cloud: CloudSun,
  calculator: Calculator,
  search: Search,
  shield: ShieldCheck,
  list: ListChecks,
  flag: Flag,
  map: MapPin,
  chart: BarChart3,
  user: UserRound,
};

export function Icon({ name, size = 18, strokeWidth = 1.8, ...props }: { name: IconName } & LucideProps) {
  const Component = ICONS[name];
  return <Component size={size} strokeWidth={strokeWidth} aria-hidden focusable="false" {...props} />;
}
