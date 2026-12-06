---
title: Road Damage Intelligence
emoji: 🛣️
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# Road Damage Intelligence

Detects road damage (cracks, potholes), scores severity and repair priority, and
shows a repair map for Karachi. Deployed automatically by GitHub Actions whenever
a new model passes the promotion gate.

- `/` dashboard (Detect, Repair map, Monitoring, Model)
- `/predict` API (POST an image), `/health`, `/monitoring`, `/docs`

Source: https://github.com/alishaahmedshamsi/road-damage-ai
