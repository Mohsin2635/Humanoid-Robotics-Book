# Tasks: Physical AI & Humanoid Robotics Textbook TOC

**Feature Branch**: `1-textbook-toc` | **Date**: 2025-12-05 | **Spec**: [specs/1-textbook-toc/spec.md](specs/1-textbook-toc/spec.md)
**Plan**: [specs/1-textbook-toc/plan.md](specs/1-textbook-toc/plan.md)

## Summary

This document outlines the tasks required to generate the complete, hierarchical Table of Contents (TOC) for the "Physical AI & Humanoid Robotics" textbook, structured into 5 parts and formatted for Docusaurus. The tasks are organized to ensure independent testability and align with the defined user stories and architectural plan.

## Phases & Tasks

### Phase 1: Setup (Project Initialization)

*   [x] T001 Create `docs` directory in the repository root
*   [x] T002 [P] Create `docs/part_i` directory
*   [x] T003 [P] Create `docs/part_ii` directory
*   [x] T004 [P] Create `docs/part_iii` directory
*   [x] T005 [P] Create `docs/part_iv` directory
*   [x] T006 [P] Create `docs/capstone_project` directory

### Phase 2: Foundational (Blocking Prerequisites)

*   [x] T007 Create `specs/1-textbook-toc/research.md` to document research findings
*   [x] T008 Document the standard chapter template in `specs/1-textbook-toc/chapter_template.md`

### Phase 3: User Story 1 - Navigate Course Modules (Priority: P1)

*Goal*: A graduate student can quickly understand the overall structure and content of the course by navigating the hierarchical TOC.
*Independent Test*: Review the generated Docusaurus file structure and TOC markdown to confirm all 5 Parts (4 modules + Capstone) are present, and chapters/topics are logically organized, providing a clear understanding of the course progression.

*   [x] T009 [US1] Generate Part I TOC structure and create `docs/part_i/index.md`
*   [x] T010 [US1] Generate Part II TOC structure and create `docs/part_ii/index.md`
*   [x] T011 [US1] Generate Part III TOC structure and create `docs/part_iii/index.md`
*   [x] T012 [US1] Generate Part IV TOC structure and create `docs/part_iv/index.md`
*   [x] T013 [US1] Generate Capstone Project TOC structure and create `docs/capstone_project/index.md`
*   [x] T014 [P] [US1] Create placeholder `index.md` for Chapter 1, Part I in `docs/part_i/chapter_1/index.md`
*   [x] T015 [P] [US1] Create placeholder `index.md` for Chapter 2, Part I in `docs/part_i/chapter_2/index.md`
*   [x] T016 [P] [US1] Create placeholder `index.md` for Chapter 3, Part I in `docs/part_i/chapter_3/index.md`
*   [x] T017 [P] [US1] Create placeholder `index.md` for Chapter 1, Part II in `docs/part_ii/chapter_1/index.md`
*   [x] T018 [P] [US1] Create placeholder `index.md` for Chapter 2, Part II in `docs/part_ii/chapter_2/index.md`
*   [x] T019 [P] [US1] Create placeholder `index.md` for Chapter 3, Part II in `docs/part_ii/chapter_3/index.md`
*   [x] T020 [P] [US1] Create placeholder `index.md` for Chapter 1, Part III in `docs/part_iii/chapter_1/index.md`
*   [x] T021 [P] [US1] Create placeholder `index.md` for Chapter 2, Part III in `docs/part_iii/chapter_2/index.md`
*   [x] T022 [P] [US1] Create placeholder `index.md` for Chapter 3, Part III in `docs/part_iii/chapter_3/index.md`
*   [x] T023 [P] [US1] Create placeholder `index.md` for Chapter 1, Part IV in `docs/part_iv/chapter_1/index.md`
*   [x] T024 [P] [US1] Create placeholder `index.md` for Chapter 2, Part IV in `docs/part_iv/chapter_2/index.md`
*   [x] T025 [P] [US1] Create placeholder `index.md` for Chapter 3, Part IV in `docs/part_iv/chapter_3/index.md`
*   [x] T026 [P] [US1] Create placeholder `index.md` for Chapter 1, Capstone Project in `docs/capstone_project/chapter_1/index.md`
*   [x] T027 [P] [US1] Create placeholder `index.md` for Chapter 2, Capstone Project in `docs/capstone_project/chapter_2/index.md`
*   [x] T028 [P] [US1] Create placeholder `index.md` for Chapter 3, Capstone Project in `docs/capstone_project/chapter_3/index.md`

### Phase 4: User Story 2 - Identify Technology and Code Focus (Priority: P2)

*Goal*: Students can easily find sections integrating core robotics technologies and providing code implementation guidance within the TOC.
*Independent Test*: Verify that technical chapters in the generated TOC explicitly mention required technologies (ROS 2, Gazebo, NVIDIA Isaac Sim, LLMs) and include a "Code Implementation/Structure" topic.

*   [x] T029 [P] [US2] Update Chapter 1, Part I TOC (`docs/part_i/index.md`) to explicitly include "ROS 2" and "Code Implementation/Structure"
*   [x] T030 [P] [US2] Update Chapter 2, Part I TOC (`docs/part_i/index.md`) to explicitly include "Sensor Systems" and "Code Implementation/Structure"
*   [x] T031 [P] [US2] Update Chapter 3, Part I TOC (`docs/part_i/index.md`) to explicitly include "Robot Kinematics" and "Code Implementation/Structure"
*   [x] T032 [P] [US2] Update Chapter 1, Part II TOC (`docs/part_ii/index.md`) to explicitly include "Robot Control" and "Code Implementation/Structure"
*   [x] T033 [P] [US2] Update Chapter 2, Part II TOC (`docs/part_ii/index.md`) to explicitly include "Motion Planning" and "Code Implementation/Structure"
*   [x] T034 [P] [US2] Update Chapter 3, Part II TOC (`docs/part_ii/index.md`) to explicitly include "Path Following" and "Code Implementation/Structure"
*   [x] T035 [P] [US2] Update Chapter 1, Part III TOC (`docs/part_iii/index.md`) to explicitly include "Perception Systems" and "Code Implementation/Structure"
*   [x] T036 [P] [US2] Update Chapter 2, Part III TOC (`docs/part_iii/index.md`) to explicitly include "SLAM" and "Code Implementation/Structure"
*   [x] T037 [P] [US2] Update Chapter 3, Part III TOC (`docs/part_iii/index.md`) to explicitly include "Object Recognition" and "Code Implementation/Structure"
*   [x] T038 [P] [US2] Update Chapter 1, Part IV TOC (`docs/part_iv/index.md`) to explicitly include "LLMs in Robotics" and "Code Implementation/Structure"
*   [x] T039 [P] [US2] Update Chapter 2, Part IV TOC (`docs/part_iv/index.md`) to explicitly include "Vision-Language Models" and "Code Implementation/Structure"
*   [x] T040 [P] [US2] Update Chapter 3, Part IV TOC (`docs/part_iv/index.md`) to explicitly include "Human-Robot Interaction" and "Code Implementation/Structure"
*   [x] T041 [P] [US2] Update Chapter 1, Capstone Project TOC (`docs/capstone_project/index.md`) to explicitly include "Project Definition" and "Code Implementation/Structure"
*   [x] T042 [P] [US2] Update Chapter 2, Capstone Project TOC (`docs/capstone_project/index.md`) to explicitly include "System Design" and "Code Implementation/Structure"
*   [x] T043 [P] [US2] Update Chapter 3, Capstone Project TOC (`docs/capstone_project/index.md`) to explicitly include "Implementation & Testing" and "Code Implementation/Structure"

### Final Phase: Polish & Cross-Cutting Concerns

*   [x] T044 Create `specs/1-textbook-toc/checklists/tasks.md` for task validation
*   [x] T045 Validate Docusaurus file structure and routing against the generated TOC
*   [x] T046 Verify consistent terminology usage (e.g., 'Node', 'V-SLAM', 'Nav2') across all generated TOC files
*   [x] T047 Confirm all generated chapter structures conceptually adhere to the standard chapter template

## Dependencies

*   Phase 1 (Setup) -> Phase 2 (Foundational)
*   Phase 2 (Foundational) -> Phase 3 (User Story 1)
*   Phase 3 (User Story 1) -> Phase 4 (User Story 2)
*   Phase 4 (User Story 2) -> Final Phase (Polish)

## Parallel Execution Opportunities

*   **Phase 1**: All `mkdir` tasks (T002-T006) can run in parallel.
*   **Phase 3**: All chapter `index.md` creation tasks (T014-T028) can run in parallel once the Part's `index.md` is created.
*   **Phase 4**: Updating individual chapter TOCs to include technology and code focus (T029-T043) can run in parallel.

## Implementation Strategy

The implementation will follow an MVP-first approach, focusing on delivering User Story 1 (Navigate Course Modules) initially. This ensures a functional, navigable textbook structure before enriching individual chapters with specific technology and code focus. Incremental delivery will proceed through the phases, with each user story being independently testable.

## Suggested MVP Scope

User Story 1: Navigate Course Modules (T009-T028).
