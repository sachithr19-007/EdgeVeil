export class MqttTopics {
  constructor(values) {
    this.events = values.events;
    this.risk_alerts = values.risk_alerts;
    this.sensor_pir = values.sensor_pir;
    this.sensor_mmwave = values.sensor_mmwave;
    this.commands = values.commands;
    this.system_status = values.system_status;
    this.device_health = values.device_health;
    this.device_heartbeat = values.device_heartbeat;
  }

  get subscribed_topics() {
    return [this.sensor_pir, this.sensor_mmwave, this.commands, this.system_status, this.device_heartbeat];
  }

  get sensor_topics() {
    return [this.sensor_pir, this.sensor_mmwave];
  }

  static fromConfig(config) {
    const prefix = config.topic_prefix;
    const choose = (override, suffix) => (override && String(override).trim() !== "" ? override : `${prefix}/${suffix}`);
    return new MqttTopics({
      events: choose(config.topic_events, "events"),
      risk_alerts: choose(config.topic_risk_alerts, "risks/alerts"),
      sensor_pir: choose(config.topic_sensor_pir, "sensors/pir"),
      sensor_mmwave: choose(config.topic_sensor_mmwave, "sensors/mmwave"),
      commands: choose(config.topic_commands, "commands"),
      system_status: choose(config.topic_system_status, "system/status"),
      device_health: choose(config.topic_device_health, "device/health"),
      device_heartbeat: choose(config.topic_device_heartbeat, "device/heartbeat"),
    });
  }
}
