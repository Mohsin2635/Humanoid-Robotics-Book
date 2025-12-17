<!--
Sync Impact Report:
Version change: 0.1.1 -> 0.2.0
Modified principles: N/A (new principles added)
Added sections:
- ### 6. Clean and Reusable Code
- ### 7. Professional and Aesthetic Delivery
Removed sections: N/A
Templates requiring updates:
- .specify/templates/plan-template.md ✅ updated
- .specify/templates/commands/sp.plan.md ✅ updated
Follow-up TODOs: N/A
-->
# Interactive Textbook Constitution: Physical AI & Humanoid Robotics
This constitution defines the rules, structure, and standards for creating the Physical AI & Humanoid Robotics textbook using Claude Code and Spec-Kit Plus.

## Core Principles

### 1. Embodied Intelligence
Every concept must explicitly connect the “Digital Brain” (LLMs, VLA models, AI reasoning) to the “Physical Body” (ROS 2 systems, controllers, sensors, actuators).
All chapters must demonstrate how intelligence becomes *embodied* through code, kinematics, simulation, and hardware interfaces.

### 2. Pedagogical Scaffolding
Every lesson must follow the strict instructional flow:
**Theory → Simulation (Gazebo / Isaac Sim) → Real-World Application**
No concept may appear without a runnable example, simulation, or hardware mapping.

### 3. Spec-Driven Development
The entire book must follow Spec-Kit Plus architecture:
- Modular chapters
- Task-flow driven structure
- Clearly defined specifications before generating content
- Reproducible code and examples

### 4. Action-Oriented Learning
No theory is allowed without:
- Executable Python/C++ ROS 2 nodes
- Gazebo/Isaac simulation snippets
- Real sensor/actuator workflows
- Hands-on exercises

### 5. Key Standards

**Architecture:**
Docusaurus (React/MDX) with `sidebar.js` serving as the canonical curriculum map.

**Chapter Structure:**
1. High-level concept explanation
2. Mathematical foundations (kinematics, dynamics, control)
3. Implementation (Python or C++ ROS 2 nodes)
4. Simulation walkthrough (Gazebo or Isaac Sim)

**VLA Integration:**
Chapters must show how OpenAI Whisper, GPT models, or similar VLA systems bind to ROS 2 topics, actions, and control loops.

**Visuals:**
- Mermaid.js for flow/state diagrams
- MDX for interactive UI components
- 3D simulation references when relevant

**Code Quality:**
- Python: PEP 8
- C++: Google Style Guide
Every snippet must be runnable and validated through Spec-Kit Plus.

### 6. Clean and Reusable Code
All code within the project must adhere to an absolutely clean and reusable structure. Any element or functionality used repeatedly must be encapsulated into a dedicated, well-defined component to enhance readability, maintainability, and scalability.

### 7. Professional and Aesthetic Delivery
All work, from the overall application/website structure to individual UI elements, must be executed in a professional and aesthetically beautiful manner. Landing pages and critical user interfaces must align with modern web design trends, featuring optimal user experience (UI/UX) and visual appeal comparable to leading platforms like Docusaurus itself.

---

## Constraints

- **Platform:** Docusaurus static site, deployed to GitHub Pages.
- **Syllabus Coverage:** Must fully implement 4 Modules + 13-Week curriculum.
- **Tooling:** Claude Code for generation, Spec-Kit Plus for structure, GitHub for versioning.
- **Audience:** Engineering students — rigorous academic depth with practical, hands-on robotics experience.

---

## Success Criteria

1. **Build Success:**
Docusaurus must build and deploy with zero errors.

2. **Curriculum Completion:**
All 13 weeks must include concepts, examples, simulations, and learning outcomes.

3. **Interactivity:**
Successful use of Spec-Kit Plus interactive components inside MDX chapters.

4. **Cognitive Bridge:**
Clear mapping from:
**LLM tokens → high-level plans → ROS 2 actions → motor torques**
This must appear in Module 4 and throughout relevant chapters.

---

## Governance

This constitution supersedes all other development practices for the book.

Any amendment requires:
- Documentation
- Approval
- Migration plan
- PR validation ensuring compliance

**Version:** 0.2.0
**Ratified:** 2025-12-04
**Last Amended:** 2025-12-05
