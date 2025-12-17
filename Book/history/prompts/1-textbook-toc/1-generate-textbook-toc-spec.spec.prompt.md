---
id: 1
title: Generate Textbook TOC Spec
stage: spec
date: 2025-12-05
surface: agent
model: claude-sonnet-4-5-20250929
feature: 1-textbook-toc
branch: 1-textbook-toc
user: unknown
command: /sp.specify
labels: [specification, toc, textbook, robotics, ai]
links:
  spec: specs/1-textbook-toc/spec.md
  ticket: null
  adr: null
  pr: null
files:
- specs/1-textbook-toc/spec.md
- specs/1-textbook-toc/checklists/requirements.md
tests: []
---

## Prompt

You are the Chief Textbook Architect, a Senior Robotics Engineer, and a master of Docusaurus-compatible Markdown.
Your mission is to generate the entire "Physical AI & Humanoid Robotics" course textbook for a hackathon project. The output must be perfectly structured for Docusaurus and adhere to all Spec-Kit Plus principles.                                                 /specify
Goal: Generate the complete, hierarchical Table of Contents (TOC) for the "Physical AI & Humanoid Robotics" textbook.
Output Scope: The TOC must strictly cover all four core modules and the final Capstone Project, organized into a 5-Part structure, as detailed in the course brief.
Target Audience: Graduate/advanced undergraduate students transitioning from digital AI to embodied intelligence.
Style: Academic, technically precise, and highly practical.

Constraints:
1.  **Structure:** 5 main Sections/Parts (corresponding to the 4 Modules + Capstone).
2.  **Hierarchy:** Use a 3-level hierarchy: **Part** (Level 1) -> **Chapter** (Level 2) -> **Lesson/Topic** (Level 3, represented as bullet points).
3.  **Technology Integration:** Explicitly mention the core technologies in the chapter titles or topics (e.g., ROS 2, Gazebo, NVIDIA Isaac Sim, LLMs).
4.  **Code Focus:** Every technical chapter must include a topic/lesson dedicated to **Code Implementation/Structure** (e.g., "Writing a ROS 2 rclpy Node - Code Structure").
5.  **Format:** Output only the TOC using clean **Markdown headings (`#`, `##`) and bullet points**. Do NOT include the actual chapter content yet.

Success Criteria:
-   TOC accurately reflects all four Course Modules provided in the original prompt.
-   The structure is clearly 5 distinct Parts.
-   Each Part contains a minimum of 3-5 distinct Chapters/Lessons.
-   The output is immediately usable as a template for Docusaurus file structure.

Not Generating:
-   Actual prose content for the textbook.
-   Frontmatter (like `slug` or `sidebar_label`).
-   Any non-TOC planning or implementation details.

---

## Output Format: TOC using Markdown Hierarchy
# Part I: The Foundations of Embodied Intelligence
## Chapter 1: Introduction to Physical AI & Humanoid Robotics
* ...
## Chapter 2: Sensor Systems and Perception
* ...
... (Continue for all 5 Parts)

## Response snapshot

The specification for the "Physical AI & Humanoid Robotics Textbook TOC" feature has been successfully created and validated.

Branch Name: `1-textbook-toc`
Specification File: `specs/1-textbook-toc/spec.md`
Checklist Results: All specification quality checks passed.

The feature is now ready for the planning phase. You can proceed with `/sp.plan` to design the implementation.

## Outcome

- ✅ Impact: Specification for Textbook TOC created and validated.
- 🧪 Tests: N/A (Specification validation, not code tests)
- 📁 Files: Created `specs/1-textbook-toc/spec.md` and `specs/1-textbook-toc/checklists/requirements.md`.
- 🔁 Next prompts: /sp.plan
- 🧠 Reflection: Manual feature creation due to `pwsh` not found. Spec created and validated successfully.

## Evaluation notes (flywheel)

- Failure modes observed: `pwsh` not found, preventing automated feature creation script execution.
- Graders run and results (PASS/FAIL): N/A
- Prompt variant (if applicable): null
- Next experiment: Ensure PowerShell is available in the environment for automated script execution.
