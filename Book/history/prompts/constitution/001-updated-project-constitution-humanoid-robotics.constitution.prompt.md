---
id: 001
title: Updated Project Constitution for Humanoid Robotics
stage: constitution
date: 2025-12-04
surface: agent
model: claude-sonnet-4-5-20250929
feature: none
branch: master
user: Mohsin
command: /sp.constitution
labels: ["constitution", "update"]
links:
  spec: null
  ticket: null
  adr: null
  pr: null
files:
  - .specify/memory/constitution.md
tests:
  null
---

## Prompt

```text
Project: Interactive Textbook: Physical AI & Humanoid Robotics

Core Principles:
- Embodied Intelligence: Every concept must bridge the gap between "Digital Brain" (LLMs) and "Physical Body" (Embedded/ROS 2).
- Pedagogical Scaffolding: Content flow must strictly follow: Theory → Simulation (Gazebo/Isaac) → Real-World Application.
- Spec-Driven Development: Strict adherence to Spec-Kit Plus architecture for modularity.
- Action-Oriented Learning: No theory without executable code or simulation examples.

Key Standards:
- Architecture: Docusaurus (React/MDX) with Sidebar.js serving as the curriculum map.
- Content Structure:
    1. Concept Explanation (High-Level)
    2. Mathematical Foundation (Kinematics/Dynamics)
    3. Implementation (Python/C++ ROS Nodes)
    4. Simulation (Isaac Sim/Gazebo)
- VLA Integration: Explicit focus on Vision-Language-Action models (linking OpenAI Whisper/GPT to ROS 2 Topics).
- Visuals: Use Mermaid.js for node graphs and state diagrams; use MDX for interactive components.
- Code Quality: Python (PEP 8) and C++ (Google Style) for all embedded examples.

Constraints:
- Platform: Docusaurus static site deployed to GitHub Pages.
- Syllabus Alignment: Must cover all 4 Modules (Nervous System, Digital Twin, AI Brain, VLA) and 13 Weeks.
- Tooling: Claude Code for generation, Spec-Kit Plus for structure.
- Target Audience: Engineering students (requires academic rigor mixed with hacker-style practicality).

Success Criteria:
- Build Success: Docusaurus build completes with zero errors.
- Syllabus Coverage: All 13 weeks documented with clear learning outcomes.
- Interactive Elements: Successful integration of "Spec-Kit Plus" interactive blocks within chapters.
- Cognitive Bridge: Clear demonstration of how LLM tokens translate to robotic motor torques.
```

## Response snapshot

The project constitution file `.specify/memory/constitution.md` has been updated with the provided project details, principles, key standards, constraints, and success criteria. The version has been set to 0.1.0 and the ratification and amendment dates set to 2025-12-04. The plan-template.md has also been updated to reflect the new constitution.

## Outcome

- ✅ Impact: Constitution updated to reflect project details.
- 🧪 Tests: null
- 📁 Files: .specify/memory/constitution.md, .specify/templates/plan-template.md
- 🔁 Next prompts: null
- 🧠 Reflection: The `create-phr.sh` script was not found, so the PHR was created using agent-native tools.

## Evaluation notes (flywheel)

- Failure modes observed: `create-phr.sh` script not found.
- Graders run and results (PASS/FAIL): null
- Prompt variant (if applicable): null
- Next experiment (smallest change to try): investigate why `create-phr.sh` was not found.
