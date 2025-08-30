# Personality Classification and Spatial Visualization

A comprehensive research project for classifying Big Five personality traits from social media posts using Large Language Models (LLMs) and creating spatial visualizations of personality patterns across German regions.

## 🔬 Overview

This project implements an end-to-end pipeline for personality analysis that combines:
- **LLM-based personality classification** using the Big Five (OCEAN) model
- **Geographic sampling** and spatial analysis
- **Interactive visualizations** showing personality trait distributions
- **Statistical validation** and hyperparameter optimization

## 📊 Key Features

- **Multi-stage data processing pipeline** for large-scale social media datasets
- **Automated bot detection** and data quality filtering
- **LLM integration** with Deepseek models for personality assessment
- **Spatial analysis** using distance-weighted interpolation
- **Interactive maps** and statistical visualizations
- **Hyperparameter optimization** for model performance tuning

## 🗂️ Project Structure

```
personality-classification-viz/
├── Data Processing/              # Data cleaning and preprocessing
│   ├── 1 Dataset Exploration.ipynb
│   ├── 8. Automated Post Detection and User Analysis Pipeline.ipynb
│   ├── 11. Geographic Assignment Pipeline for Users.ipynb
│   └── ...
├── Geographic Sampling/          # Spatial sampling and filtering
│   ├── Data Sampling.ipynb
│   └── Filtering the Geotagged Social Media Posts for Sampled Users.ipynb
├── LLM Personality Classification/ # Core personality classification
│   ├── Main LLM-Based Big Five Personality Classification from User Posts.ipynb
│   └── Post Level Mitigated Reasoning LLM-Based Big Five Personality Classification from User Posts.ipynb
├── Hyperparameter Performance Analysis/ # Model optimization
│   └── Hyperparameter Performance Analysis.ipynb
├── Visualization/                # Spatial visualization and analysis
│   ├── 1, spatial_grid_computer.py
│   ├── 2, spatial_visualization.py
│   ├── 3, reliability_map.py
│   ├── 4, user_count_visualization.py
│   ├── 5, Spatial Trait Interaction Visualizer.py
│   └── 6, spatial_data_analyser_stats.py
├── german_shapefile/            # Geographic boundary data
├── requirements.txt             # Python dependencies
└── README.md                   # This file
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Ollama (for LLM inference)
- Git

### Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd personality-classification-viz
   ```

2. **Create and activate virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Ollama (for LLM inference):**
   ```bash
   # Install Ollama (visit https://ollama.ai for instructions)
   # Pull the required model
   ollama pull deepseek-r1:32b
   ```

### Quick Start

1. **Data Processing:**
   Start with `Data Processing/1 Dataset Exploration.ipynb` to understand your data structure.

2. **Geographic Sampling:**
   Use `Geographic Sampling/Data Sampling.ipynb` to create geographically balanced samples.

3. **Personality Classification:**
   Run `LLM Personality Classification/Main LLM-Based Big Five Personality Classification from User Posts.ipynb` for personality scoring.

4. **Visualization:**
   Execute the visualization scripts in the `Visualization/` folder to create spatial maps.

## 📖 Methodology

### 1. Data Processing Pipeline
- **Data Exploration**: Initial dataset analysis and quality assessment
- **Bot Detection**: Automated identification of bot accounts and spam content
- **Geographic Assignment**: Linking users to German states using coordinate data
- **Quality Filtering**: Removing suspicious users and low-quality content

### 2. Geographic Sampling
- **Stratified Sampling**: Balanced user selection across German states
- **Spatial Filtering**: Geographic constraint application for analysis focus

### 3. LLM Personality Classification
- **Text Aggregation**: Combining multiple posts per user for analysis
- **Prompt Engineering**: Optimized prompts for Big Five personality assessment
- **API Integration**: Seamless interaction with Ollama/Deepseek models
- **Result Validation**: JSON parsing and score validation

### 4. Spatial Analysis
- **Grid-based Interpolation**: Distance-weighted personality score computation
- **UTM Projections**: Accurate geographic distance calculations
- **Uncertainty Quantification**: Reliability mapping for spatial predictions

### 5. Visualization
- **Interactive Maps**: Folium-based geographic visualizations
- **Statistical Plots**: Seaborn/Matplotlib-based analysis charts
- **Correlation Analysis**: Trait interaction and relationship mapping

## 🧠 Big Five Personality Model (OCEAN)

The project analyzes five key personality dimensions:

- **Openness**: Creativity, curiosity, openness to new experiences
- **Conscientiousness**: Organization, discipline, reliability
- **Extraversion**: Sociability, assertiveness, energy level
- **Agreeableness**: Cooperation, trust, empathy
- **Neuroticism**: Emotional stability, anxiety, stress response

Each trait is scored on a 1-5 scale with detailed justifications provided by the LLM.

## ⚙️ Configuration

### Key Parameters
- **LLM Settings**: Temperature (0.1 optimal), model selection, API endpoints
- **Spatial Analysis**: Grid resolution (5km default), distance weighting (45km radius)
- **Processing**: Chunk sizes, retry mechanisms, timeout values

### File Paths
Update file paths in each notebook to match your data location:
```python
INPUT_DATA_FILEPATH = 'your_data_file.csv'
OUTPUT_SCORES_FILEPATH = 'personality_scores.csv'
```

## 📊 Output Files

- **Personality Scores**: CSV files with user OCEAN scores and justifications
- **Spatial Grids**: Geographic personality distribution data
- **Visualizations**: PNG/HTML maps and statistical plots
- **Analysis Reports**: Performance metrics and validation results

## 🔧 Hyperparameter Optimization

The project includes systematic evaluation of LLM parameters:
- **Temperature Range**: 0.1-0.7 tested
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score
- **Cross-validation**: Multiple trait evaluation
- **Optimal Settings**: Temperature=0.1 for best F1-Score (0.7947)

## 📈 Performance

### Model Performance (Temperature=0.1)
- **Average Accuracy**: 80%
- **Average F1-Score**: 79.47%
- **Processing Speed**: ~1-2 users/second (depending on post count)
- **Memory Usage**: Chunked processing for large datasets

## 🗺️ Spatial Features

- **Geographic Coverage**: German states with population-based sampling
- **Spatial Resolution**: 5km grid cells for detailed analysis
- **Distance Weighting**: 45km radius with 7-slope decay
- **Coordinate Systems**: UTM projection for accurate distance calculation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 Citation

If you use this work in your research, please cite:

```bibtex
@thesis{waheed2025personality,
  title={Personality Classification and Spatial Visualization using Large Language Models},
  author={Waheed, Ridwan},
  year={2025},
  institution={Your Institution}
}
```

## ⚠️ Important Notes

### Data Privacy
- Ensure compliance with social media platform terms of service
- Implement proper data anonymization procedures
- Follow GDPR and other applicable privacy regulations

### LLM Considerations
- Results depend on LLM model quality and prompt engineering
- Consider potential biases in LLM outputs
- Validate results against established personality assessment tools

### Performance Tips
- Use SSD storage for large datasets
- Monitor memory usage during processing
- Consider distributed computing for very large datasets

## 🐛 Troubleshooting

### Common Issues

1. **Memory Errors**: Reduce chunk sizes in processing notebooks
2. **LLM API Failures**: Check Ollama installation and model availability
3. **Geographic Errors**: Verify shapefile coordinate reference systems
4. **Missing Dependencies**: Run `pip install -r requirements.txt`

### Support
- Check existing GitHub issues
- Review notebook documentation
- Verify data format requirements

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Deepseek AI** for the language model
- **Ollama** for local LLM inference
- **GeoPandas** and **Shapely** for spatial analysis
- **Folium** for interactive mapping
- **German Federal Statistical Office** for administrative boundaries

---

**Author**: Ridwan Waheed  
**Last Updated**: August 2025  
**Version**: 1.0.0