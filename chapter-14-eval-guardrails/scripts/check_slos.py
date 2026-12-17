#!/usr/bin/env python
"""
Script para verificar SLOs e gerar alertas
"""

import sys
import os
import time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from llm_observability.alerting import SLOMonitor, SLO, AlertSeverity


def main():
    monitor = SLOMonitor()

    # Registrar SLOs
    slo_latency = SLO(
        name="latency_p95",
        description="Latência p95",
        sli="latency_p95",
        target=2000.0,
        window="1h",
        alert_on_burn_rate=2.0,
    )
    monitor.add_slo(slo_latency)

    # Simular algumas medições
    for i in range(100):
        monitor.record("latency_p95", 1500.0 + i * 10)

    # Verificar SLOs
    alerts = monitor.check_slos()
    print(f"Alertas gerados: {len(alerts)}")
    for alert in alerts:
        print(f"  [{alert.severity.value}] {alert.name}: {alert.message}")


if __name__ == "__main__":
    main()
