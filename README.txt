======================================================================
ECOSTAY: SMART ENERGY EFFICIENCY OPTIMIZATION SYSTEM
======================================================================

1. PROJECT OBJECTIVE:
This data science product provides an integrated application framework that 
links seasonal room booking demand models directly to structural thermal load 
calculations. By translating occupancy fluctuations into exact HVAC utility scale 
adjustments, hotel operators can optimize climate infrastructure deployment and 
significantly eliminate energy waste.

2. TOOLS AND TECHNOLOGIES USED:
- Programming Language: Python 3.10+
- Web Framework: Streamlit
- Machine Learning Framework: Scikit-Learn
- Visualizations: Plotly Express & Plotly Graph Objects
- Scientific Computing: Pandas, NumPy

3. LOCAL INSTALLATION STEPS:
Ensure Python is installed on your local operating environment. Open a clean 
command terminal inside the extracted project archive directory and complete 
the following installation sequence:

  a. Create an isolated virtual environment:
     python -m venv venv
     
  b. Activate the virtual environment:
     - On Windows terminal:  venv\Scripts\activate
     - On macOS/Linux terminal: source venv/bin/activate
     
  c. Install mandatory project library requirements:
     pip install -r requirements.txt

4. EXECUTION COMMAND:
Run the following execution statement within your active terminal directory to 
launch the web interface locally:
     streamlit run app.py

5. COMPONENT INPUTS & OUTPUTS:
- SIDEBAR INPUTS: 
  * Booking Metrics: Target Arrival Month, Guest Density, Length of Stay.
  * Architectural Metrics: Surface Area (m²), Wall Area (m²), Roof Area (m²), 
    Building Height (m).
- SYSTEM VISUALIZATIONS & OUTPUTS:
  * Metric KPIs for real-time occupancy and adjusted utility constraints.
  * Comparative clustered bar charts highlighting saved unadjusted thermal margins.
  * Interactive seasonal and structural scatter/line plots across dataset boundaries.
======================================================================
