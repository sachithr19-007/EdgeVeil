function Icon({ size = 18, children, className = "", ...props }) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
      {...props}
    >
      {children}
    </svg>
  );
}

export function LogoIcon(props) {
  return (
    <Icon {...props}>
      <path d="M12 3.2 19 6v5.4c0 4.4-2.9 7.9-7 9.4-4.1-1.5-7-5-7-9.4V6l7-2.8Z" />
      <path d="M9 12.2 11 14.2 15.2 9.8" />
    </Icon>
  );
}

export function OverviewIcon(props) {
  return (
    <Icon {...props}>
      <rect x="3.5" y="3.5" width="7" height="7" rx="1.8" />
      <rect x="13.5" y="3.5" width="7" height="7" rx="1.8" />
      <rect x="3.5" y="13.5" width="7" height="7" rx="1.8" />
      <rect x="13.5" y="13.5" width="7" height="7" rx="1.8" />
    </Icon>
  );
}

export function MonitoringIcon(props) {
  return (
    <Icon {...props}>
      <path d="M3.5 8.5A2.5 2.5 0 0 1 6 6h2l1.2-1.8h5.6L16 6h2a2.5 2.5 0 0 1 2.5 2.5v8A2.5 2.5 0 0 1 18 19H6a2.5 2.5 0 0 1-2.5-2.5v-8Z" />
      <circle cx="12" cy="12.2" r="3.2" />
    </Icon>
  );
}

export function EventsIcon(props) {
  return (
    <Icon {...props}>
      <path d="M8 6h12M8 12h12M8 18h12" />
      <circle cx="4" cy="6" r="1" />
      <circle cx="4" cy="12" r="1" />
      <circle cx="4" cy="18" r="1" />
    </Icon>
  );
}

export function AlertsIcon(props) {
  return (
    <Icon {...props}>
      <path d="M12 4 3.6 18.4a1 1 0 0 0 .9 1.6h15a1 1 0 0 0 .9-1.6L12 4Z" />
      <path d="M12 9.5v4.2" />
      <circle cx="12" cy="16.6" r="0.6" fill="currentColor" stroke="none" />
    </Icon>
  );
}

export function DeviceIcon(props) {
  return (
    <Icon {...props}>
      <rect x="6" y="6" width="12" height="12" rx="2.2" />
      <path d="M9.5 3.5V6M14.5 3.5V6M9.5 18v2.5M14.5 18v2.5M3.5 9.5H6M3.5 14.5H6M18 9.5h2.5M18 14.5h2.5" />
      <rect x="9.6" y="9.6" width="4.8" height="4.8" rx="1" />
    </Icon>
  );
}

export function AuditIcon(props) {
  return (
    <Icon {...props}>
      <path d="M7 3.5h7l4 4V20a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V4.5a1 1 0 0 1 1-1Z" />
      <path d="M14 3.5V8h4" />
      <path d="M9 12.5h6M9 16h4" />
    </Icon>
  );
}

export function SettingsIcon(props) {
  return (
    <Icon {...props}>
      <path d="M4 7h9M17 7h3M4 17h3M11 17h9M4 12h5M13 12h7" />
      <circle cx="15" cy="7" r="2" />
      <circle cx="9" cy="17" r="2" />
      <circle cx="11" cy="12" r="2" />
    </Icon>
  );
}

export function BellIcon(props) {
  return (
    <Icon {...props}>
      <path d="M6 9.8a6 6 0 0 1 12 0c0 4 1.5 5.2 1.5 5.2h-15S6 13.8 6 9.8Z" />
      <path d="M10 18.2a2.2 2.2 0 0 0 4 0" />
    </Icon>
  );
}

export function CameraIcon(props) {
  return (
    <Icon {...props}>
      <rect x="3" y="6.5" width="12.5" height="11" rx="2" />
      <path d="M15.5 10.5 21 7.5v9l-5.5-3" />
      <path d="M3 3 21 21" />
    </Icon>
  );
}

export function CameraPlainIcon(props) {
  return (
    <Icon {...props}>
      <rect x="3" y="6.5" width="12.5" height="11" rx="2" />
      <path d="M15.5 10.5 21 7.5v9l-5.5-3" />
    </Icon>
  );
}

export function WifiIcon(props) {
  return (
    <Icon {...props}>
      <path d="M4 9.5a13 13 0 0 1 16 0M7 13a8.5 8.5 0 0 1 10 0M9.8 16.2a4 4 0 0 1 4.4 0" />
      <circle cx="12" cy="19.2" r="0.7" fill="currentColor" stroke="none" />
    </Icon>
  );
}

export function ServerIcon(props) {
  return (
    <Icon {...props}>
      <rect x="3.5" y="4.5" width="17" height="6" rx="2" />
      <rect x="3.5" y="13.5" width="17" height="6" rx="2" />
      <circle cx="7" cy="7.5" r="0.7" fill="currentColor" stroke="none" />
      <circle cx="7" cy="16.5" r="0.7" fill="currentColor" stroke="none" />
      <path d="M11 7.5h6M11 16.5h6" />
    </Icon>
  );
}

export function PirIcon(props) {
  return (
    <Icon {...props}>
      <circle cx="12" cy="12" r="2" />
      <path d="M8.2 8.2a5.4 5.4 0 0 0 0 7.6M15.8 8.2a5.4 5.4 0 0 1 0 7.6M5.4 5.4a9.3 9.3 0 0 0 0 13.2M18.6 5.4a9.3 9.3 0 0 1 0 13.2" />
    </Icon>
  );
}

export function RelayIcon(props) {
  return (
    <Icon {...props}>
      <rect x="3.5" y="7" width="17" height="10" rx="3" />
      <circle cx="8" cy="12" r="2" />
      <path d="M13 12h4" />
    </Icon>
  );
}

export function ActivityIcon(props) {
  return (
    <Icon {...props}>
      <path d="M3 12h4l2.4-6 4.2 12L16 12h5" />
    </Icon>
  );
}

export function ShieldCheckIcon(props) {
  return (
    <Icon {...props}>
      <path d="M12 3.2 19 6v5.4c0 4.4-2.9 7.9-7 9.4-4.1-1.5-7-5-7-9.4V6l7-2.8Z" />
      <path d="M9 12.2 11 14.2 15.2 9.8" />
    </Icon>
  );
}

export function LockIcon(props) {
  return (
    <Icon {...props}>
      <rect x="5" y="10.5" width="14" height="9.5" rx="2.2" />
      <path d="M8 10.5V8a4 4 0 0 1 8 0v2.5" />
      <circle cx="12" cy="15.2" r="1" fill="currentColor" stroke="none" />
    </Icon>
  );
}

export function ClockIcon(props) {
  return (
    <Icon {...props}>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M12 7.5V12l3 1.8" />
    </Icon>
  );
}

export function RefreshIcon(props) {
  return (
    <Icon {...props}>
      <path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3" />
      <path d="M19.8 4.8v4.4h-4.4" />
    </Icon>
  );
}

export function ArrowUpDownIcon(props) {
  return (
    <Icon {...props}>
      <path d="M8 4v16M8 4 5 7M8 4l3 3M16 20V4M16 20l-3-3M16 20l3-3" />
    </Icon>
  );
}

export function ChevronRightIcon(props) {
  return (
    <Icon {...props}>
      <path d="m9 5 7 7-7 7" />
    </Icon>
  );
}

export function SparkIcon(props) {
  return (
    <Icon {...props}>
      <path d="M12 3.5 13.8 9l5.7 1.8-5.7 1.8L12 18.5l-1.8-5.9L4.5 10.8 10.2 9 12 3.5Z" />
    </Icon>
  );
}
