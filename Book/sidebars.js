// @ts-check

/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
const sidebars = {
  tutorialSidebar: [
    'part_i/index',  // Part I: The Foundations of Embodied Intelligence
    {
      type: 'category',
      label: 'Part I: The Foundations of Embodied Intelligence',
      items: [
        'part_i/chapter_1/index',
        'part_i/chapter_2/index',
        'part_i/chapter_3/index'
      ],
    },
    'part_ii/index', // Part II: Control Systems and Locomotion
    {
      type: 'category',
      label: 'Part II: Control Systems and Locomotion',
      items: [
        'part_ii/chapter_1/index',
        'part_ii/chapter_2/index',
        'part_ii/chapter_3/index'
      ],
    },
    'part_iii/index', // Part III: Perception and Cognitive Systems
    {
      type: 'category',
      label: 'Part III: Perception and Cognitive Systems',
      items: [
        'part_iii/chapter_1/index',
        'part_iii/chapter_2/index',
        'part_iii/chapter_3/index'
      ],
    },
    'part_iv/index', // Part IV: AI Integration and Human-Robot Interaction
    {
      type: 'category',
      label: 'Part IV: AI Integration and Human-Robot Interaction',
      items: [
        'part_iv/chapter_1/index',
        'part_iv/chapter_2/index',
        'part_iv/chapter_3/index'
      ],
    },
    'capstone_project/index', // Capstone Project: Integrated Physical AI System
    {
      type: 'category',
      label: 'Capstone Project: Integrated Physical AI System',
      items: [
        'capstone_project/chapter_1/index',
        'capstone_project/chapter_2/index',
        'capstone_project/chapter_3/index'
      ],
    },
  ],
};

module.exports = sidebars;