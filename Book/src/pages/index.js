import React, { useState, useEffect } from 'react';
import clsx from 'clsx';
import Link from '@docusaurus/Link';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import Layout from '@theme/Layout';
import styles from './index.module.css';
import image from '../../static/img/robot-1.jpg';
import image2 from '../../static/img/robot-2.jpg';
import image3 from '../../static/img/robot-3.jpg';
import image4 from '../../static/img/robot-4.jpg';
import image5 from '../../static/img/robot-5.jpg';

// Humanoid-related images
const sliderImages = [
  image,
  image2,
  image3,
  image4,
  image5
];

function HeroFullscreen() {
  const {siteConfig} = useDocusaurusContext();
  const [currentImageIndex, setCurrentImageIndex] = useState(0);

  useEffect(() => {
    const interval = setInterval(() => {
      setCurrentImageIndex((prevIndex) =>
        prevIndex === sliderImages.length - 1 ? 0 : prevIndex + 1
      );
    }, 5000); // Change image every 5 seconds

    return () => clearInterval(interval);
  }, []);

  return (
    <section className={clsx('hero hero--primary', styles.heroFullscreen)}>
      <div className={styles.sliderContainer}>
        {sliderImages.map((img, index) => (
          <img
            key={index}
            src={img}
            alt={`Humanoid robot ${index + 1}`}
            className={clsx(
              styles.sliderImage,
              index === currentImageIndex && styles.active
            )}
          />
        ))}
      </div>

      <div className={styles.heroContent}>
        <h1 className="hero__title">{siteConfig.title}</h1>
        <p className="hero__subtitle">{siteConfig.tagline}</p>
        <div className={styles.heroButtons}>
          <Link
            className={clsx('button button--secondary button--lg', styles.ctaButton, styles.primaryCta)}
            to="/part_i">
            Start Learning
          </Link>
          <Link
            className={clsx('button button--outline button--secondary button--lg margin-left--md', styles.ctaButton, styles.secondaryCta)}
            to="/part_i">
            View Contents
          </Link>
        </div>
      </div>
    </section>
  );
}

function FeatureSection() {
  const features = [
    {
      title: 'Physical AI',
      description: 'Understand the principles of embodied intelligence that bridge digital AI and physical robotics.',
    },
    {
      title: 'Humanoid Systems',
      description: 'Explore the complex engineering challenges of creating human-like robotic systems.',
    },
    {
      title: 'Practical Implementation',
      description: 'Learn through hands-on examples with ROS 2, Gazebo, NVIDIA Isaac Sim, and LLM integration.',
    },
  ];

  return (
    <section className={styles.featuresGrid}>
      <div className="container">
        <div className="row">
          {features.map((feature, index) => (
            <div key={index} className="col col--4">
              <div className={clsx('card', styles.featureItem)}>
                <div className="card__body text--center">
                  <div className={styles.featureIcon}>🤖</div>
                  <h3 className={styles.featureTitle}>{feature.title}</h3>
                  <p className={styles.featureDescription}>{feature.description}</p>
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}

function ChapterPreview() {
  const chapters = [
    {
      title: 'Part I: Foundations',
      description: 'Physical AI basics, sensor systems, and robot kinematics'
    },
    {
      title: 'Part II: Control',
      description: 'Locomotion, motion planning, and trajectory generation'
    },
    {
      title: 'Part III: Perception',
      description: 'Computer vision, SLAM, and cognitive systems'
    },
    {
      title: 'Part IV: AI Integration',
      description: 'LLMs, vision-language models, and HRI'
    }
  ];

  return (
    <section className={styles.featureSection}>
      <div className="container text--center">
        <h2>Textbook Structure</h2>
        <p>Comprehensive coverage of humanoid robotics from fundamentals to advanced applications</p>

        <div className="row">
          {chapters.map((chapter, index) => (
            <div key={index} className="col col--3">
              <div className={clsx('card', styles.chapterCard)}>
                <div className="card__body">
                  <h4>{chapter.title}</h4>
                  <p>{chapter.description}</p>
                </div>
              </div>
            </div>
          ))}
        </div>

        <div className="row margin-top--lg">
          <div className="col col--12">
            <div className={clsx('card', styles.chapterCard)}>
              <div className="card__body">
                <h4>Capstone Project</h4>
                <p>Integrated system design and implementation</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

export default function Home() {
  const {siteConfig} = useDocusaurusContext();
  return (
    <Layout
      title={`Welcome to ${siteConfig.title}`}
      description="A comprehensive textbook on Physical AI and Humanoid Robotics">
      <HeroFullscreen />
      <main>
        <FeatureSection />
        <ChapterPreview />
      </main>
    </Layout>
  );
}