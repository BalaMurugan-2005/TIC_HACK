from flask import Flask, render_template, request, jsonify, send_file
import joblib
import numpy as np
import pandas as pd
import re
import io
import matplotlib.pyplot as plt
import seaborn as sns
from functools import wraps
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.utils import ImageReader
from io import BytesIO
import base64

app = Flask(__name__)

# Initialize variables
model = None
crop_encoder = None
season_encoder = None
state_encoder = None
available_crops = []
available_seasons = []
available_states = []

# Load model and encoders
try:
    model = joblib.load(r"C:\Users\Balamurugan P\OneDrive\Desktop\new\AgriTech\Crop Yield Prediction\crop_yield_app\models\xgb_crop_model.pkl")
    crop_encoder = joblib.load(r"C:\Users\Balamurugan P\OneDrive\Desktop\new\AgriTech\Crop Yield Prediction\crop_yield_app\models\Crop_encoder.pkl")
    season_encoder = joblib.load(r"C:\Users\Balamurugan P\OneDrive\Desktop\new\AgriTech\Crop Yield Prediction\crop_yield_app\models\Season_encoder.pkl")
    
    # Fix this path - you need to point to the actual state encoder file
    state_encoder = joblib.load(r"C:\Users\Balamurugan P\OneDrive\Desktop\new\AgriTech\Crop Yield Prediction\crop_yield_app\models\State_encoder.pkl")  # Changed path
    
    # Get available options from encoders
    available_crops = sorted(crop_encoder.classes_.tolist())
    available_seasons = sorted(season_encoder.classes_.tolist())
    available_states = sorted(state_encoder.classes_.tolist())
    
    print("Models loaded successfully!")
    print(f"Available crops: {len(available_crops)}")
    print(f"Available seasons: {len(available_seasons)}")
    print(f"Available states: {len(available_states)}")
    
except Exception as e:
    print(f"Error loading models: {str(e)}")
    # Provide fallback values that match your data
    available_crops = ["Rice", "Wheat", "Maize", "Pulses", "Oilseeds"]
    available_seasons = ["Kharif", "Rabi", "Whole Year", "Autumn", "Winter", "Summer", "Spring"]
    available_states = ["Andhra Pradesh", "Uttar Pradesh", "Punjab", "Maharashtra", "Karnataka"]
    print("Using fallback values due to model loading error")

# Input validation helper functions
def validate_required_fields(required_fields):
    def decorator(f):
        @wraps(f)
        def decorated_function(*args, **kwargs):
            for field in required_fields:
                if field not in request.form or not request.form[field].strip():
                    return jsonify({'success': False, 'error': f'Missing required field: {field}'}), 400
            return f(*args, **kwargs)
        return decorated_function
    return decorator

def sanitize_numeric_input(value, min_val=None, max_val=None, field_name=""):
    """Sanitize and validate numeric input"""
    try:
        # Remove any non-numeric characters except decimal point and minus
        cleaned = re.sub(r'[^0-9.-]', '', str(value))
        num_value = float(cleaned)
        
        if min_val is not None and num_value < min_val:
            raise ValueError(f"{field_name} must be at least {min_val}")
        if max_val is not None and num_value > max_val:
            raise ValueError(f"{field_name} must be at most {max_val}")
            
        return num_value
    except ValueError as e:
        raise ValueError(f"Invalid {field_name}: {str(e)}")

def sanitize_input(text, max_length=255):
    """Sanitize text input"""
    if not isinstance(text, str):
        return ""
    return text.strip()[:max_length]

def validate_year(year):
    """Validate year input"""
    try:
        year_int = int(year)
        if year_int < 1900 or year_int > 2100:
            raise ValueError("Year must be between 1900 and 2100")
        return year_int
    except ValueError as e:
        raise ValueError(f"Invalid year: {str(e)}")

def create_yield_efficiency_chart(yield_value, efficiency):
    """Create a visualization of yield efficiency"""
    plt.figure(figsize=(8, 6))
    
    # Define efficiency levels and their ranges
    efficiency_levels = ['Very Low', 'Low', 'Moderate', 'High', 'Very High']
    efficiency_ranges = [0, 1, 2, 3, 4, 5]
    
    # Map efficiency text to numerical value for plotting
    efficiency_map = {'Very Low': 0.5, 'Low': 1.5, 'Moderate': 2.5, 'High': 3.5, 'Very High': 4.5}
    efficiency_value = efficiency_map.get(efficiency, 2.5)
    
    # Create the chart
    plt.barh(efficiency_levels, efficiency_ranges[1:], color=['#ff6b6b', '#ff9e6b', '#ffe66b', '#90ee90', '#2ecc71'])
    plt.barh(efficiency, efficiency_value, color='#2d8f85')
    plt.xlabel('Efficiency Level')
    plt.title('Yield Efficiency Rating')
    plt.xlim(0, 5)
    
    # Save to buffer
    buffer = BytesIO()
    plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
    buffer.seek(0)
    plt.close()
    
    return base64.b64encode(buffer.getvalue()).decode('utf-8')

@app.route('/')
def index():
    return render_template('index.html', 
                         crops=available_crops, 
                         seasons=available_seasons, 
                         states=available_states)

@app.route('/analyze', methods=['POST'])
@validate_required_fields(['crop', 'year', 'season', 'state', 'area', 'production', 'rainfall'])
def analyze():
    try:
        form = request.form

        # Sanitize and validate all inputs
        crop = sanitize_input(form['crop'], 50)
        year = validate_year(form['year'])
        season = sanitize_input(form['season'], 20)
        state = sanitize_input(form['state'], 50)
        area = sanitize_numeric_input(form['area'], 0, 1000000, "Area")
        production = sanitize_numeric_input(form['production'], 0, 1000000, "Production")
        rainfall = sanitize_numeric_input(form['rainfall'], 0, 10000, "Rainfall")

        # Validate against encoder classes
        if crop not in crop_encoder.classes_:
            return jsonify({'success': False, 'error': f"Unknown crop: {crop}. Available: {', '.join(available_crops[:5])}..."}), 400
        if season not in season_encoder.classes_:
            return jsonify({'success': False, 'error': f"Unknown season: {season}. Available: {', '.join(available_seasons)}"}), 400
        if state not in state_encoder.classes_:
            return jsonify({'success': False, 'error': f"Unknown state: {state}. Available: {', '.join(available_states[:5])}..."}), 400

        # Encode values
        crop_encoded = crop_encoder.transform([crop])[0]
        season_encoded = season_encoder.transform([season])[0]
        state_encoded = state_encoder.transform([state])[0]

        # Prepare features
        features = np.array([[crop_encoded, year, season_encoded, state_encoded, area, rainfall, production]])

        # Predict yield
        predicted_yield = float(round(model.predict(features)[0], 2))
        
        # Calculate actual yield (production/area)
        actual_yield = production / area if area > 0 else 0
        
        # Calculate yield ratio (predicted vs actual)
        yield_ratio = predicted_yield / actual_yield if actual_yield > 0 else 0
        
        # Determine efficiency level
        if yield_ratio > 1.2:
            efficiency = "Very High"
            efficiency_note = "Exceptional yield efficiency! Your farming practices are excellent."
        elif yield_ratio > 1.0:
            efficiency = "High"
            efficiency_note = "Great yield efficiency. You're doing better than expected."
        elif yield_ratio > 0.8:
            efficiency = "Moderate"
            efficiency_note = "Good yield efficiency. There's room for improvement."
        elif yield_ratio > 0.6:
            efficiency = "Low"
            efficiency_note = "Below average yield efficiency. Consider improving farming practices."
        else:
            efficiency = "Very Low"
            efficiency_note = "Poor yield efficiency. Significant improvements needed."
        
        # Rainfall analysis
        if rainfall > 1000:
            rainfall_impact = "Excessive"
            rainfall_note = "Rainfall might be too high for optimal growth. Consider drainage solutions."
        elif rainfall > 600:
            rainfall_impact = "Optimal"
            rainfall_note = "Rainfall is in the optimal range for most crops."
        else:
            rainfall_impact = "Insufficient"
            rainfall_note = "Rainfall is below optimal. Consider irrigation solutions."
        
        # Generate recommendations based on analysis
        recommendations = []
        
        if efficiency in ["Low", "Very Low"]:
            recommendations.append("Consider soil testing to identify nutrient deficiencies.")
            recommendations.append("Use high-quality seeds and certified planting material.")
            recommendations.append("Implement proper irrigation scheduling based on crop needs.")
        
        if rainfall_impact == "Excessive":
            recommendations.append("Improve field drainage to prevent waterlogging.")
            recommendations.append("Consider raised bed cultivation for better water management.")
        elif rainfall_impact == "Insufficient":
            recommendations.append("Implement drip irrigation for water efficiency.")
            recommendations.append("Apply mulch to conserve soil moisture.")
        
        if yield_ratio < 0.9:
            recommendations.append("Optimize fertilizer application based on soil test results.")
            recommendations.append("Consider crop rotation to improve soil health.")
        
        # Season-specific tips
        season_tips = {
            "Kharif": "Ensure proper drainage during monsoon season. Monitor for pest outbreaks.",
            "Rabi": "Manage irrigation carefully as water availability may be limited. Protect from frost.",
            "Whole Year": "Implement staggered planting for continuous harvest. Monitor soil health regularly.",
            "Autumn": "Prepare for early winter conditions. Harvest before frost sets in.",
            "Winter": "Protect crops from frost damage. Use row covers if necessary.",
            "Summer": "Ensure adequate irrigation. Provide shade for temperature-sensitive crops.",
            "Spring": "Ideal planting time for many crops. Monitor for early pest problems."
        }
        
        season_tip = season_tips.get(season, "Monitor crop growth regularly and adjust practices as needed.")
        
        # Create visualization
        chart_image = create_yield_efficiency_chart(predicted_yield, efficiency)

        # Return comprehensive analysis
        return jsonify({
            'success': True,
            'prediction': predicted_yield,
            'actual_yield': round(actual_yield, 2),
            'yield_ratio': round(yield_ratio, 2),
            'params': {
                'crop': crop,
                'year': year,
                'season': season,
                'state': state,
                'area': area,
                'production': production,
                'rainfall': rainfall
            },
            'analysis': {
                'efficiency': efficiency,
                'efficiency_note': efficiency_note,
                'rainfall_impact': rainfall_impact,
                'rainfall_note': rainfall_note,
                'recommendations': recommendations,
                'season_tip': season_tip,
                'yield_efficiency': round(actual_yield, 2),
                'chart_image': chart_image
            }
        })

    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        app.logger.error(f"Analysis error: {str(e)}")
        return jsonify({'success': False, 'error': 'Analysis failed. Please check your inputs.'}), 500

@app.route('/download_report', methods=['POST'])
def download_report():
    try:
        # Get all parameters from the form
        params = {}
        for key in ['crop', 'year', 'season', 'state', 'area', 'production', 'rainfall']:
            params[key] = request.form.get(key)
        
        prediction = request.form.get('prediction')
        actual_yield = request.form.get('actual_yield')
        efficiency = request.form.get('efficiency')
        recommendations = request.form.get('recommendations', '').split('|')
        chart_image = request.form.get('chart_image', '')
        
        # Create PDF
        buffer = io.BytesIO()
        p = canvas.Canvas(buffer, pagesize=letter)
        
        # Add content to PDF
        p.setFont("Helvetica-Bold", 16)
        p.drawString(100, 750, "Crop Yield Analysis Report")
        
        p.setFont("Helvetica", 12)
        p.drawString(100, 720, f"Predicted Yield: {prediction} tons/hectare")
        p.drawString(100, 700, f"Actual Yield: {actual_yield} tons/hectare")
        p.drawString(100, 680, f"Efficiency Rating: {efficiency}")
        
        p.drawString(100, 650, "Input Parameters:")
        y_position = 630
        
        for key, value in params.items():
            p.drawString(120, y_position, f"{key.capitalize()}: {value}")
            y_position -= 20
            
        p.drawString(100, y_position - 20, "Recommendations:")
        y_position -= 40
        
        for recommendation in recommendations:
            if recommendation:  # Skip empty recommendations
                p.drawString(120, y_position, f"• {recommendation}")
                y_position -= 20
                if y_position < 100:  # Add new page if needed
                    p.showPage()
                    p.setFont("Helvetica", 12)
                    y_position = 750
        
        # Add chart image if available
        if chart_image:
            try:
                p.showPage()
                p.setFont("Helvetica-Bold", 14)
                p.drawString(100, 750, "Yield Efficiency Analysis")
                
                # Decode and add image
                chart_data = base64.b64decode(chart_image)
                img_buffer = BytesIO(chart_data)
                img = ImageReader(img_buffer)
                p.drawImage(img, 100, 500, width=400, height=300)
            except:
                pass  # Skip image if there's an error
        
        p.save()
        buffer.seek(0)
        
        return send_file(buffer, as_attachment=True, download_name='crop_yield_analysis_report.pdf', mimetype='application/pdf')
    
    except Exception as e:
        app.logger.error(f"Report generation error: {str(e)}")
        return jsonify({'success': False, 'error': 'Failed to generate report'}), 500

@app.route('/model_info')
def model_info():
    """Endpoint to get information about the loaded model"""
    try:
        return jsonify({
            'success': True,
            'model_type': str(type(model)).split("'")[1],
            'crop_count': len(available_crops),
            'season_count': len(available_seasons),
            'state_count': len(available_states),
            'sample_crops': available_crops[:5],
            'sample_seasons': available_seasons,
            'sample_states': available_states[:5]
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# Global error handlers
@app.errorhandler(400)
def bad_request(error):
    return jsonify({'success': False, 'error': 'Bad request'}), 400

@app.errorhandler(500)
def internal_error(error):
    app.logger.error(f"Internal error: {str(error)}")
    return jsonify({'success': False, 'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5502)