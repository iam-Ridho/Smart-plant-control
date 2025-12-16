const express = require('express');
const mqtt = require('mqtt');
const cors = require('cors');
const { GoogleGenAI } = require('@google/genai');
const tf = require('@tensorflow/tfjs');
const path = require('path');
const fs = require('fs');
const AutoRetrainSystem = require('./autoRetrain');

const app = express();
const PORT = 3000;

app.use(cors());
app.use(express.json());
app.use(express.static('public'));
app.use('/models', express.static(path.join(__dirname, 'models')));

// ============================================
// GEMINI AI SETUP
// ============================================
const GEMINI_API_KEY = 'AIzaSyAwYI1cSMUBFEmDdMXm-pwAyhpd4bQg584';
let genAI = null;

try {
    genAI = new GoogleGenAI({ apiKey: GEMINI_API_KEY });
    console.log('✅ Gemini AI initialized');
} catch (error) {
    console.error('❌ Gemini AI failed:', error.message);
}

// ============================================
// SYSTEM CONFIGURATION
// ============================================
let systemConfig = {
    ml_auto_predict: true,
    ai_auto_analysis: false,
    ai_analysis_interval: 1800000,
    ai_analysis_threshold: 20,
    plant_name: '',
    ai_to_ml_feedback: true,
    auto_export_training_data: true,
    auto_retrain_enabled: true,
    auto_retrain_min_samples: 100,
    auto_retrain_schedule: '0 2 * * *'
};

let aiAnalysisHistory = [];
let lastAIAnalysisTime = Date.now();
let dataPointsSinceLastAI = 0;
let aiRequestCount = 0;
let lastAIRequestTime = Date.now();
let trainingDataQueue = [];
const TRAINING_DATA_FILE = path.join(__dirname, 'ai_training_data.csv');

// ============================================
// AUTO-RETRAIN SYSTEM
// ============================================
let autoRetrain = null;

function initializeAutoRetrain() {
    autoRetrain = new AutoRetrainSystem({
        minSamples: systemConfig.auto_retrain_min_samples,
        retrainInterval: systemConfig.auto_retrain_schedule,
        pythonPath: 'python',
        scriptPath: './retrain_model.py',
        trainingDataFile: TRAINING_DATA_FILE,
        autoReload: true,
        enabled: systemConfig.auto_retrain_enabled
    });

    autoRetrain.onModelReload(async () => {
        await loadModelAfterServerStart();
    });

    autoRetrain.start();
}

// ============================================
// MACHINE LEARNING SETUP
// ============================================
let mlModel = null;
let scalerParams = null;
let mlPredictions = [];

async function loadMLModel() {
    try {
        console.log('🤖 Checking ML model files...');
        const modelPath = path.join(__dirname, 'models', 'plant-model', 'model.json');
        if (!fs.existsSync(modelPath)) {
            console.warn('⚠️  Model not found at', modelPath);
            return false;
        }
        console.log('✅ Model files found');
        return true;
    } catch (error) {
        console.error('❌ ML Model check failed:', error.message);
        return false;
    }
}

async function loadModelAfterServerStart() {
    try {
        const modelUrl = `http://localhost:${PORT}/models/plant-model/model.json`;
        console.log('🔄 Loading ML model from:', modelUrl);
        
        if (mlModel) {
            mlModel.dispose();
            console.log('🗑️  Old model disposed');
        }
        
        mlModel = await tf.loadLayersModel(modelUrl);
        console.log('✅ ML Model loaded successfully');
        
        const scalerPath = path.join(__dirname, 'scaler_params.json');
        if (fs.existsSync(scalerPath)) {
            scalerParams = JSON.parse(fs.readFileSync(scalerPath, 'utf8'));
            console.log('✅ Scaler parameters loaded');
        } else {
            scalerParams = {
                mean: [50.0, 11.5, 3.5, 25.0, 60.0],
                scale: [28.87, 6.93, 2.02, 5.77, 17.32]
            };
        }
        console.log('🎯 ML System ready');
        return true;
    } catch (error) {
        console.error('❌ Model loading failed:', error.message);
        return false;
    }
}

function normalizeFeatures(features, mean, scale) {
    return features.map((val, idx) => (val - mean[idx]) / scale[idx]);
}

async function runMLPrediction(moisture, hour, daysSinceWater, temperature, airHumidity) {
    if (!mlModel || !scalerParams) {
        throw new Error('ML model not loaded');
    }
    try {
        const features = [moisture, hour, daysSinceWater, temperature, airHumidity];
        const normalized = normalizeFeatures(features, scalerParams.mean, scalerParams.scale);
        const inputTensor = tf.tensor2d([normalized]);
        const prediction = mlModel.predict(inputTensor);
        const score = (await prediction.data())[0];
        inputTensor.dispose();
        prediction.dispose();
        return {
            score: score,
            needs_water: score > 0.5,
            confidence: score * 100,
            features: { moisture, hour, daysSinceWater, temperature, airHumidity }
        };
    } catch (error) {
        console.error('❌ Prediction error:', error);
        throw error;
    }
}

// Hybrid prediction: ML + AI analysis (realtime adjustment)
async function runHybridPrediction(moisture, hour, daysSinceWater, temperature, airHumidity, aiAnalysis = null) {
    try {
        // Get base ML prediction
        const mlPrediction = await runMLPrediction(moisture, hour, daysSinceWater, temperature, airHumidity);
        
        // If no AI analysis, return ML prediction as-is
        if (!aiAnalysis) {
            return {
                ...mlPrediction,
                method: 'ml_only',
                ai_adjusted: false
            };
        }
        
        // Extract AI recommendation
        const recommendation = aiAnalysis.recommendation?.toLowerCase() || '';
        const urgentAction = aiAnalysis.urgent_action?.toLowerCase() || '';
        const healthStatus = aiAnalysis.health_status?.toLowerCase() || '';
        
        // Determine AI's water need assessment
        let aiNeedsWater = false;
        let aiConfidence = 0.5;
        
        if (urgentAction && urgentAction !== 'null') {
            aiNeedsWater = true;
            aiConfidence = 0.9;
        } else if (recommendation.includes('siram') || recommendation.includes('water')) {
            aiNeedsWater = true;
            aiConfidence = 0.75;
        } else if (healthStatus.includes('buruk') || healthStatus.includes('perlu perhatian')) {
            aiNeedsWater = true;
            aiConfidence = 0.7;
        } else if (healthStatus.includes('sangat baik') || healthStatus.includes('baik')) {
            aiNeedsWater = false;
            aiConfidence = 0.6;
        }
        
        // Hybrid calculation: Weighted average of ML and AI
        // ML weight: 0.7 (70%), AI weight: 0.3 (30%)
        const mlWeight = 0.7;
        const aiWeight = 0.3;
        
        const mlScore = mlPrediction.score;
        const aiScore = aiNeedsWater ? aiConfidence : (1 - aiConfidence);
        
        const hybridScore = (mlScore * mlWeight) + (aiScore * aiWeight);
        const hybridConfidence = hybridScore * 100;
        const hybridNeedsWater = hybridScore > 0.5;
        
        return {
            score: hybridScore,
            needs_water: hybridNeedsWater,
            confidence: hybridConfidence,
            method: 'hybrid_ml_ai',
            ai_adjusted: true,
            ml_prediction: {
                score: mlScore,
                needs_water: mlPrediction.needs_water,
                confidence: mlPrediction.confidence
            },
            ai_assessment: {
                needs_water: aiNeedsWater,
                confidence: aiConfidence * 100,
                recommendation: aiAnalysis.recommendation,
                health_status: aiAnalysis.health_status
            },
            features: { moisture, hour, daysSinceWater, temperature, airHumidity }
        };
    } catch (error) {
        console.error('❌ Hybrid prediction error:', error);
        throw error;
    }
}

async function predictNextWateringSchedule(currentMoisture, currentHour, daysSinceWater, temperature, airHumidity) {
    if (!mlModel || !scalerParams) {
        throw new Error('ML model not loaded');
    }
    
    try {
        // Simulasi prediksi untuk beberapa jam ke depan
        // Asumsi: kelembaban menurun sekitar 0.5-2% per jam tergantung kondisi
        const moistureDecreaseRate = temperature > 30 ? 1.5 : temperature > 25 ? 1.0 : 0.5;
        const maxHoursAhead = 168; // 7 hari ke depan
        const checkInterval = 3; // Cek setiap 3 jam
        
        let predictedTime = null;
        let predictedMoisture = currentMoisture;
        let hoursAhead = 0;
        
        // Cek prediksi saat ini dulu
        const currentPred = await runMLPrediction(
            currentMoisture, 
            currentHour, 
            daysSinceWater, 
            temperature, 
            airHumidity
        );
        
        // Jika sudah perlu air sekarang, prediksi jadwal berikutnya setelah penyiraman
        if (currentPred.needs_water) {
            // Simulasi setelah penyiraman (moisture kembali ke 70%)
            predictedMoisture = 70;
            daysSinceWater = 0;
        }
        
        // Simulasi ke depan (maksimal 40 iterasi untuk performa)
        const maxIterations = 40;
        let iterations = 0;
        
        for (let h = 0; h <= maxHoursAhead && iterations < maxIterations; h += checkInterval) {
            iterations++;
            const futureHour = (currentHour + h) % 24;
            const futureDaysSinceWater = daysSinceWater + (h / 24);
            const futureMoisture = Math.max(0, predictedMoisture - (moistureDecreaseRate * h));
            
            if (futureMoisture <= 0) {
                predictedTime = {
                    hours: h,
                    days: (h / 24).toFixed(1),
                    timestamp: Date.now() + (h * 60 * 60 * 1000),
                    moisture_at_time: '0.0',
                    confidence: '90.0',
                    method: 'moisture_depleted'
                };
                break;
            }
            
            const futurePred = await runMLPrediction(
                futureMoisture,
                futureHour,
                futureDaysSinceWater,
                temperature,
                airHumidity
            );
            
            // Jika prediksi menunjukkan perlu air
            if (futurePred.needs_water && futurePred.score > 0.6) {
                predictedTime = {
                    hours: h,
                    days: (h / 24).toFixed(1),
                    timestamp: Date.now() + (h * 60 * 60 * 1000),
                    moisture_at_time: futureMoisture.toFixed(1),
                    confidence: futurePred.confidence.toFixed(1),
                    method: 'ml_prediction'
                };
                break;
            }
        }
        
        // Jika tidak ditemukan dalam 7 hari, prediksi berdasarkan tren
        if (!predictedTime) {
            // Hitung kapan moisture akan mencapai threshold (30%)
            const thresholdMoisture = 30;
            const hoursToThreshold = (predictedMoisture - thresholdMoisture) / moistureDecreaseRate;
            
            if (hoursToThreshold > 0 && hoursToThreshold <= maxHoursAhead) {
                predictedTime = {
                    hours: Math.ceil(hoursToThreshold),
                    days: (hoursToThreshold / 24).toFixed(1),
                    timestamp: Date.now() + (hoursToThreshold * 60 * 60 * 1000),
                    moisture_at_time: thresholdMoisture.toFixed(1),
                    confidence: '85.0',
                    method: 'threshold_based'
                };
            } else {
                // Default: 3 hari dari sekarang
                predictedTime = {
                    hours: 72,
                    days: '3.0',
                    timestamp: Date.now() + (72 * 60 * 60 * 1000),
                    moisture_at_time: Math.max(0, predictedMoisture - (moistureDecreaseRate * 72)).toFixed(1),
                    confidence: '75.0',
                    method: 'default'
                };
            }
        }
        
        return {
            success: true,
            current_prediction: currentPred,
            next_watering: {
                ...predictedTime,
                date: new Date(predictedTime.timestamp).toISOString(),
                readable_date: new Date(predictedTime.timestamp).toLocaleString('id-ID', {
                    weekday: 'long',
                    year: 'numeric',
                    month: 'long',
                    day: 'numeric',
                    hour: '2-digit',
                    minute: '2-digit'
                }),
                time_until: {
                    hours: predictedTime.hours,
                    days: parseFloat(predictedTime.days),
                    readable: formatTimeUntil(predictedTime.hours)
                }
            },
            current_conditions: {
                moisture: currentMoisture,
                hour: currentHour,
                days_since_water: daysSinceWater,
                temperature: temperature,
                air_humidity: airHumidity
            }
        };
    } catch (error) {
        console.error('❌ Next watering prediction error:', error);
        throw error;
    }
}

function formatTimeUntil(hours) {
    if (hours < 24) {
        return `${hours} jam lagi`;
    } else {
        const days = Math.floor(hours / 24);
        const remainingHours = hours % 24;
        if (remainingHours === 0) {
            return `${days} hari lagi`;
        } else {
            return `${days} hari ${remainingHours} jam lagi`;
        }
    }
}

// ============================================
// AI TO ML FEEDBACK
// ============================================
function convertAIAnalysisToTrainingData(aiAnalysis, sensorData) {
    try {
        const moisture = sensorData.moisture;
        const hour = new Date().getHours();
        const daysSinceWater = (Date.now() - lastWateringTime) / (1000 * 60 * 60 * 24);
        const temperature = sensorData.temperature || 25;
        const airHumidity = sensorData.air_humidity || 60;
        
        let needsWater = 0;
        
        const recommendation = aiAnalysis.recommendation?.toLowerCase() || '';
        const urgentAction = aiAnalysis.urgent_action?.toLowerCase() || '';
        const healthStatus = aiAnalysis.health_status?.toLowerCase() || '';
        
        if (urgentAction && urgentAction !== 'null') {
            needsWater = 1;
        } else if (recommendation.includes('siram') || recommendation.includes('water')) {
            needsWater = 1;
        } else if (healthStatus.includes('buruk') || healthStatus.includes('perlu perhatian')) {
            needsWater = 1;
        } else if (moisture < 40) {
            needsWater = 1;
        }
        
        return {
            moisture: moisture,
            hour: hour,
            days_since_water: daysSinceWater,
            temperature: temperature,
            air_humidity: airHumidity,
            needs_water: needsWater,
            source: 'ai_analysis',
            plant_name: aiAnalysis.plant_name || systemConfig.plant_name,
            ai_confidence: aiAnalysis.health_status,
            timestamp: new Date().toISOString()
        };
    } catch (error) {
        console.error('❌ Error converting AI to training data:', error);
        return null;
    }
}

function saveTrainingData(dataRow) {
    try {
        const csvRow = `${dataRow.moisture},${dataRow.hour},${dataRow.days_since_water},${dataRow.temperature},${dataRow.air_humidity},${dataRow.needs_water}\n`;
        
        if (!fs.existsSync(TRAINING_DATA_FILE)) {
            const header = 'moisture,hour,days_since_water,temperature,air_humidity,needs_water\n';
            fs.writeFileSync(TRAINING_DATA_FILE, header);
            console.log('📝 Created new training data file');
        }
        
        fs.appendFileSync(TRAINING_DATA_FILE, csvRow);
        console.log(`💾 Training data saved: moisture=${dataRow.moisture}%, needs_water=${dataRow.needs_water}`);
        
        return true;
    } catch (error) {
        console.error('❌ Error saving training data:', error);
        return false;
    }
}

function exportTrainingDataJSON() {
    try {
        const jsonFile = path.join(__dirname, 'training_data_export.json');
        const exportData = {
            exported_at: new Date().toISOString(),
            total_samples: trainingDataQueue.length,
            plant_name: systemConfig.plant_name,
            data: trainingDataQueue
        };
        
        fs.writeFileSync(jsonFile, JSON.stringify(exportData, null, 2));
        console.log(`📤 Exported ${trainingDataQueue.length} samples to JSON`);
        
        return jsonFile;
    } catch (error) {
        console.error('❌ Export failed:', error);
        return null;
    }
}

// ============================================
// AI ANALYSIS
// ============================================
async function runAIAnalysis(moisture, historyData = null, plantName = null) {
    if (!genAI) {
        throw new Error('Gemini AI not available');
    }

    const now = Date.now();
    if (now - lastAIRequestTime < 60000) {
        if (aiRequestCount >= 10) {
            throw new Error('Rate limit: Too many AI requests. Please wait.');
        }
    } else {
        aiRequestCount = 0;
        lastAIRequestTime = now;
    }
    aiRequestCount++;

    try {
        const plant = plantName || systemConfig.plant_name || 'tanaman';

        let historyStr = '';
        if (historyData && Array.isArray(historyData)) {
            historyStr = historyData.slice(-24).map(d => d.moisture).join(', ');
        } else if (sensorData.length > 0) {
            historyStr = sensorData.slice(-24).map(d => d.moisture).join(', ');
        }

        // Get current sensor data for DHT
        let temperature = null;
        let airHumidity = null;
        if (lastSensor.temperature !== undefined) {
            temperature = lastSensor.temperature;
        }
        if (lastSensor.air_humidity !== undefined) {
            airHumidity = lastSensor.air_humidity;
        }

        let mlContext = '';
        if (mlPredictions.length > 0) {
            const lastPrediction = mlPredictions[mlPredictions.length - 1];
            mlContext = `\n- Prediksi ML: ${lastPrediction.needs_water ? 'Perlu disiram' : 'Tidak perlu disiram'} (confidence: ${lastPrediction.confidence.toFixed(1)}%)`;
        }

        let dhtContext = '';
        if (temperature !== null && airHumidity !== null) {
            dhtContext = `\n- Suhu lingkungan: ${temperature.toFixed(1)}°C\n- Kelembaban udara: ${airHumidity.toFixed(1)}%`;
        }

        const prompt = `Anda adalah ahli pertanian dan spesialis perawatan tanaman.

TANAMAN: ${plant}

KONDISI SAAT INI:
- Kelembaban tanah: ${moisture}%
- Riwayat kelembaban 24 jam terakhir: ${historyStr || 'Tidak ada data'}${dhtContext}${mlContext}

TUGAS ANDA:
1. Identifikasi karakteristik tanaman "${plant}"
2. Analisis apakah kelembaban ${moisture}% sesuai untuk "${plant}"
3. Berikan rekomendasi perawatan yang SPESIFIK
4. Berikan tips praktis

Format JSON (HANYA JSON, tanpa markdown):
{
  "plant_identified": "Nama lengkap tanaman",
  "recommendation": "Rekomendasi singkat dan actionable",
  "watering_schedule": "Jadwal penyiraman",
  "moisture_analysis": "Analisis kelembaban",
  "optimal_moisture_range": "Rentang optimal",
  "tips": ["Tip 1", "Tip 2", "Tip 3"],
  "health_status": "Sangat Baik/Baik/Perlu Perhatian/Buruk",
  "urgent_action": "Tindakan segera atau null",
  "sunlight_needs": "Kebutuhan cahaya",
  "ideal_temperature": "Suhu ideal"
}`;

        const response = await genAI.models.generateContent({
            model: 'gemini-2.5-flash',
            contents: prompt
        });

        let text = response.text.trim();
        text = text.replace(/```json\n?/g, '').replace(/```\n?/g, '').trim();
        const jsonMatch = text.match(/\{[\s\S]*\}/);

        if (jsonMatch) {
            const result = JSON.parse(jsonMatch[0]);
            result.plant_name = plant;
            return result;
        } else {
            return {
                plant_name: plant,
                plant_identified: plant,
                recommendation: text,
                watering_schedule: "Sesuaikan dengan kondisi",
                moisture_analysis: `Kelembaban ${moisture}% untuk ${plant}`,
                optimal_moisture_range: "40-80%",
                tips: ["Pantau kelembaban secara rutin"],
                health_status: "Baik",
                urgent_action: null,
                sunlight_needs: "-",
                ideal_temperature: "-"
            };
        }
    } catch (error) {
        if (error.status === 429) {
            throw new Error('Rate limit exceeded. Please wait a few minutes.');
        }
        console.error('❌ AI Analysis error:', error);
        throw error;
    }
}

// ============================================
// MQTT SETUP
// ============================================
const mqttOptions = {
    clientId: 'nodejs-plant-' + Math.random().toString(16).substr(2, 8),
    username: 'ridho',
    password: 'Ridho123.',
    protocol: 'mqtts',
    port: 8883,
    reconnectPeriod: 5000,
    connectTimeout: 30000,
    clean: true,
    rejectUnauthorized: true
};

const mqttClient = mqtt.connect(
    'mqtts://f6c3bd764c054b5089d29b5a566ebaa1.s1.eu.hivemq.cloud:8883',
    mqttOptions
);

let sensorData = [];
let lastSensor = {};
let lastWateringTime = loadLastWateringTime();
let pumpStatus = 'off';
let autoMode = false;
const MAX_HISTORY = 1000;

function loadLastWateringTime() {
    try {
        const filePath = path.join(__dirname, 'last_watering.json');
        if (fs.existsSync(filePath)) {
            const data = JSON.parse(fs.readFileSync(filePath, 'utf8'));
            console.log(`💧 Last watering loaded: ${new Date(data.timestamp).toLocaleString()}`);
            return data.timestamp;
        }
    } catch (error) {
        console.error('Error loading watering time:', error);
    }
    return Date.now();
}

function saveLastWateringTime(timestamp) {
    try {
        const filePath = path.join(__dirname, 'last_watering.json');
        fs.writeFileSync(filePath, JSON.stringify({
            timestamp: timestamp,
            date: new Date(timestamp).toISOString()
        }));
        console.log(`💾 Watering time saved: ${new Date(timestamp).toLocaleString()}`);
    } catch (error) {
        console.error('Error saving watering time:', error);
    }
}

mqttClient.on('connect', () => {
    console.log('✅ MQTT Connected');
    mqttClient.subscribe(['plant/sensor', 'plant/status'], (err) => {
        if (!err) console.log('✅ Subscribed to topics');
    });
});

mqttClient.on('error', (error) => {
    console.error('❌ MQTT Error:', error.message);
});

mqttClient.on('message', async (topic, message) => {
    try {
        const data = JSON.parse(message.toString());

        if (topic === 'plant/sensor') {
            data.timestamp = new Date().toISOString();
            lastSensor = data;
            
            if (data.pump_status !== undefined) pumpStatus = data.pump_status;
            if (data.auto_mode !== undefined) autoMode = data.auto_mode;

            sensorData.push(data);
            if (sensorData.length > MAX_HISTORY) sensorData.shift();

            console.log(`📊 Sensor: ${data.moisture}% | Pump: ${pumpStatus}`);
            
            if (systemConfig.ml_auto_predict && mlModel && scalerParams) {
                try {
                    const hour = new Date().getHours();
                    const daysSinceWater = (Date.now() - lastWateringTime) / (1000 * 60 * 60 * 24);
                    // Use sensor data if available, otherwise use defaults
                    const temperature = data.temperature || 25;
                    const airHumidity = data.air_humidity || 60;
                    
                    // Check if we should use hybrid prediction (ML + AI)
                    let prediction;
                    let latestAIAnalysis = null;
                    
                    if (systemConfig.ai_auto_analysis && genAI && systemConfig.plant_name && aiAnalysisHistory.length > 0) {
                        // Use latest AI analysis for hybrid prediction
                        latestAIAnalysis = aiAnalysisHistory[aiAnalysisHistory.length - 1];
                        prediction = await runHybridPrediction(
                            data.moisture, 
                            hour, 
                            daysSinceWater, 
                            temperature, 
                            airHumidity,
                            latestAIAnalysis
                        );
                    } else {
                        // Use ML prediction only
                        prediction = await runMLPrediction(data.moisture, hour, daysSinceWater, temperature, airHumidity);
                    }
                    
                    const predictionData = { ...prediction, timestamp: new Date().toISOString(), auto: true };
                    mlPredictions.push(predictionData);
                    if (mlPredictions.length > 100) mlPredictions.shift();
                    if (prediction.needs_water) {
                        const method = prediction.method || 'ml_only';
                        console.log(`🌱 ${method === 'hybrid_ml_ai' ? 'Hybrid (ML+AI)' : 'ML'}: Water needed (${prediction.confidence.toFixed(1)}%)`);
                    }
                    mqttClient.publish('plant/ml/prediction', JSON.stringify(predictionData));
                } catch (error) {
                    console.error('❌ Auto ML error:', error.message);
                }
            }

            // Auto AI Analysis (realtime) - triggers AI analysis that will influence next ML prediction
            if (systemConfig.ai_auto_analysis && genAI && systemConfig.plant_name) {
                const now = Date.now();
                const timeSinceLastAI = now - lastAIAnalysisTime;
                const shouldTriggerAI = 
                    (timeSinceLastAI >= systemConfig.ai_analysis_interval) || // Interval-based (30 menit)
                    (data.moisture <= systemConfig.ai_analysis_threshold) || // Threshold-based (≤20%)
                    (dataPointsSinceLastAI >= 20); // Data points-based (20 readings)
                
                if (shouldTriggerAI) {
                    try {
                        console.log('🤖 Auto AI Analysis triggered...');
                        const history = sensorData.slice(-24);
                        const analysis = await runAIAnalysis(
                            data.moisture, 
                            history.map(d => ({ moisture: d.moisture })), 
                            systemConfig.plant_name
                        );
                        
                        const aiData = {
                            success: true,
                            ...analysis,
                            generated_at: new Date().toISOString(),
                            moisture: data.moisture,
                            auto: true
                        };
                        
                        aiAnalysisHistory.push(aiData);
                        if (aiAnalysisHistory.length > 50) aiAnalysisHistory.shift();
                        
                        lastAIAnalysisTime = now;
                        dataPointsSinceLastAI = 0;
                        
                        console.log(`✅ Auto AI Analysis completed: ${analysis.health_status}`);
                        console.log(`   → Will influence next ML prediction via hybrid method`);
                        
                        // AI to ML feedback (training data)
                        if (systemConfig.ai_to_ml_feedback) {
                            const trainingRow = convertAIAnalysisToTrainingData(analysis, data);
                            if (trainingRow) {
                                trainingDataQueue.push(trainingRow);
                                if (systemConfig.auto_export_training_data) {
                                    saveTrainingData(trainingRow);
                                }
                                console.log(`🎓 Training data collected: ${trainingDataQueue.length} samples`);
                            }
                        }
                    } catch (error) {
                        console.error('❌ Auto AI Analysis error:', error.message);
                    }
                } else {
                    dataPointsSinceLastAI++;
                }
            }
        }
        
        if (topic === 'plant/status') {
            if (data.pump !== undefined) {
                pumpStatus = data.pump;
                if (data.pump === 'on') {
                    lastWateringTime = Date.now();
                    saveLastWateringTime(lastWateringTime);
                }
            }
            if (data.auto !== undefined) autoMode = data.auto;
        }
    } catch (error) {
        console.error('❌ Message error:', error.message);
    }
});

// ============================================
// API ENDPOINTS
// ============================================

app.get('/api/config', (req, res) => {
    res.json({
        success: true,
        config: systemConfig,
        status: {
            ml_model_loaded: mlModel !== null,
            ai_available: genAI !== null,
            training_data_samples: trainingDataQueue.length,
            auto_retrain_enabled: systemConfig.auto_retrain_enabled
        }
    });
});

app.post('/api/config', (req, res) => {
    const { 
        ml_auto_predict, 
        ai_auto_analysis, 
        plant_name, 
        ai_to_ml_feedback,
        auto_retrain_enabled,
        auto_retrain_min_samples,
        auto_retrain_schedule
    } = req.body;
    
    if (ml_auto_predict !== undefined) systemConfig.ml_auto_predict = ml_auto_predict;
    if (ai_auto_analysis !== undefined) systemConfig.ai_auto_analysis = ai_auto_analysis;
    if (plant_name !== undefined) {
        systemConfig.plant_name = plant_name;
        console.log(`🌱 Plant set to: ${plant_name}`);
    }
    if (ai_to_ml_feedback !== undefined) {
        systemConfig.ai_to_ml_feedback = ai_to_ml_feedback;
        console.log(`🔄 AI→ML feedback: ${ai_to_ml_feedback ? 'Enabled' : 'Disabled'}`);
    }
    
    if (auto_retrain_enabled !== undefined) {
        systemConfig.auto_retrain_enabled = auto_retrain_enabled;
        if (autoRetrain) {
            if (auto_retrain_enabled) {
                autoRetrain.start();
            } else {
                autoRetrain.stop();
            }
        }
    }
    if (auto_retrain_min_samples !== undefined) {
        systemConfig.auto_retrain_min_samples = auto_retrain_min_samples;
    }
    if (auto_retrain_schedule !== undefined) {
        systemConfig.auto_retrain_schedule = auto_retrain_schedule;
    }
    
    res.json({ success: true, config: systemConfig });
});

app.get('/api/sensor/latest', (req, res) => {
    res.json({ ...lastSensor, pump_status: pumpStatus, auto_mode: autoMode });
});

app.get('/api/sensor/history', (req, res) => {
    const limit = parseInt(req.query.limit) || 100;
    res.json(sensorData.slice(-limit));
});

app.get('/api/status', (req, res) => {
    const daysSinceWater = (Date.now() - lastWateringTime) / (1000 * 60 * 60 * 24);
    res.json({
        success: true,
        pump_status: pumpStatus,
        auto_mode: autoMode,
        plant_name: systemConfig.plant_name,
        last_watering: new Date(lastWateringTime).toISOString(),
        days_since_watering: daysSinceWater.toFixed(2),
        hours_since_watering: ((Date.now() - lastWateringTime) / (1000 * 60 * 60)).toFixed(1),
        mqtt_connected: mqttClient.connected,
        timestamp: new Date().toISOString()
    });
});

app.post('/api/watering/manual', (req, res) => {
    const { timestamp } = req.body;
    
    if (timestamp) {
        lastWateringTime = new Date(timestamp).getTime();
    } else {
        lastWateringTime = Date.now();
    }
    
    saveLastWateringTime(lastWateringTime);
    
    const daysSince = (Date.now() - lastWateringTime) / (1000 * 60 * 60 * 24);
    
    res.json({
        success: true,
        message: 'Last watering time updated',
        last_watering: new Date(lastWateringTime).toISOString(),
        days_since: daysSince.toFixed(2)
    });
});

app.get('/api/watering/stats', (req, res) => {
    const daysSince = (Date.now() - lastWateringTime) / (1000 * 60 * 60 * 24);
    const hoursSince = (Date.now() - lastWateringTime) / (1000 * 60 * 60);
    
    res.json({
        success: true,
        last_watering: {
            timestamp: lastWateringTime,
            date: new Date(lastWateringTime).toISOString(),
            readable: new Date(lastWateringTime).toLocaleString('id-ID')
        },
        time_since: {
            days: daysSince.toFixed(2),
            hours: hoursSince.toFixed(1),
            minutes: Math.floor(hoursSince * 60)
        },
        should_water: daysSince >= 2
    });
});

app.post('/api/control/pump', (req, res) => {
    const { action, duration } = req.body;
    if (!mqttClient.connected) {
        return res.status(503).json({ success: false, error: 'MQTT not connected' });
    }
    mqttClient.publish('plant/control', JSON.stringify({ pump: action, duration: duration || 5000 }), (err) => {
        if (err) return res.status(500).json({ success: false, error: 'Publish failed' });
        pumpStatus = action;
        if (action === 'on') {
            lastWateringTime = Date.now();
            saveLastWateringTime(lastWateringTime);
        }
        res.json({ success: true, message: `Pump ${action}` });
    });
});

app.post('/api/control/mode', (req, res) => {
    const { auto } = req.body;
    if (!mqttClient.connected) {
        return res.status(503).json({ success: false, error: 'MQTT not connected' });
    }
    mqttClient.publish('plant/control', JSON.stringify({ auto }), (err) => {
        if (err) return res.status(500).json({ success: false, error: 'Publish failed' });
        autoMode = auto;
        res.json({ success: true, message: `Auto mode: ${auto}` });
    });
});

app.get('/api/analytics', (req, res) => {
    if (sensorData.length === 0) {
        return res.json({ message: 'No data', average_moisture: 0, total_readings: 0 });
    }
    const moistures = sensorData.map(d => d.moisture);
    const avg = moistures.reduce((a, b) => a + b, 0) / moistures.length;
    res.json({
        average_moisture: avg.toFixed(2),
        min_moisture: Math.min(...moistures),
        max_moisture: Math.max(...moistures),
        total_readings: sensorData.length,
        ml_predictions: mlPredictions.length,
        ai_analysis_count: aiAnalysisHistory.length,
        training_data_collected: trainingDataQueue.length
    });
});

app.get('/api/health', (req, res) => {
    res.json({
        status: 'ok',
        mqtt_connected: mqttClient.connected,
        ai_enabled: genAI !== null,
        ml_enabled: mlModel !== null,
        data_points: sensorData.length,
        uptime: process.uptime(),
        current_plant: systemConfig.plant_name || 'Not set',
        ai_ml_feedback: systemConfig.ai_to_ml_feedback,
        auto_retrain: autoRetrain ? autoRetrain.getStats() : null
    });
});

app.post('/api/ml/predict', async (req, res) => {
    if (!mlModel || !scalerParams) {
        return res.status(503).json({ error: 'ML model not loaded' });
    }
    try {
        const { moisture, hour, days_since_water, temperature, air_humidity } = req.body;
        if (moisture === undefined) return res.status(400).json({ error: 'Missing moisture' });
        const prediction = await runMLPrediction(
            moisture,
            hour || new Date().getHours(),
            days_since_water || 0,
            temperature || 25,
            air_humidity || 60
        );
        res.json({ success: true, ...prediction, timestamp: new Date().toISOString() });
    } catch (error) {
        res.status(500).json({ error: 'Prediction failed', message: error.message });
    }
});

app.get('/api/ml/predictions', (req, res) => {
    const limit = parseInt(req.query.limit) || 50;
    res.json(mlPredictions.slice(-limit));
});

app.get('/api/ml/next-watering', async (req, res) => {
    if (!mlModel || !scalerParams) {
        return res.status(503).json({ error: 'ML model not loaded' });
    }
    try {
        // Ambil data sensor terbaru
        const latestSensor = lastSensor.moisture !== undefined ? lastSensor : 
            (sensorData.length > 0 ? sensorData[sensorData.length - 1] : null);
        
        if (!latestSensor || latestSensor.moisture === undefined) {
            return res.status(400).json({ error: 'No sensor data available' });
        }
        
        const moisture = latestSensor.moisture;
        const hour = new Date().getHours();
        const daysSinceWater = (Date.now() - lastWateringTime) / (1000 * 60 * 60 * 24);
        const temperature = latestSensor.temperature || 25;
        const airHumidity = latestSensor.air_humidity || 60;
        
        const prediction = await predictNextWateringSchedule(
            moisture,
            hour,
            daysSinceWater,
            temperature,
            airHumidity
        );
        
        res.json(prediction);
    } catch (error) {
        res.status(500).json({ 
            error: 'Prediction failed', 
            message: error.message 
        });
    }
});

app.post('/api/ai/advice', async (req, res) => {
    if (!genAI) {
        return res.status(503).json({ error: 'AI not available' });
    }
    try {
        const { moisture, history, plant_name } = req.body;
        
        if (moisture === undefined) {
            return res.status(400).json({ error: 'Missing moisture value' });
        }
        
        if (!plant_name || plant_name.trim() === '') {
            return res.status(400).json({ error: 'Please specify plant name' });
        }

        if (plant_name) {
            systemConfig.plant_name = plant_name;
        }

        const analysis = await runAIAnalysis(moisture, history, plant_name);
        
        const aiData = {
            success: true,
            ...analysis,
            generated_at: new Date().toISOString(),
            moisture: moisture,
            auto: false
        };
        
        aiAnalysisHistory.push(aiData);
        if (aiAnalysisHistory.length > 50) aiAnalysisHistory.shift();
        
        if (systemConfig.ai_to_ml_feedback && lastSensor.moisture !== undefined) {
            const trainingRow = convertAIAnalysisToTrainingData(analysis, lastSensor);
            if (trainingRow) {
                trainingDataQueue.push(trainingRow);
                
                if (systemConfig.auto_export_training_data) {
                    saveTrainingData(trainingRow);
                }
                
                console.log(`🎓 Training data collected: ${trainingDataQueue.length} samples`);
            }
        }
        
        res.json(aiData);
    } catch (error) {
        res.status(500).json({ error: 'AI advice failed', message: error.message });
    }
});

app.get('/api/ai/history', (req, res) => {
    const limit = parseInt(req.query.limit) || 20;
    res.json(aiAnalysisHistory.slice(-limit));
});

// AUTO-RETRAIN ENDPOINTS
app.get('/api/retrain/stats', (req, res) => {
    if (!autoRetrain) {
        return res.status(503).json({ error: 'Auto-retrain not initialized' });
    }
    res.json(autoRetrain.getStats());
});

app.get('/api/retrain/history', (req, res) => {
    if (!autoRetrain) {
        return res.status(503).json({ error: 'Auto-retrain not initialized' });
    }
    const limit = parseInt(req.query.limit) || 10;
    res.json({
        success: true,
        history: autoRetrain.getHistory(limit)
    });
});

app.post('/api/retrain/check', async (req, res) => {
    if (!autoRetrain) {
        return res.status(503).json({ error: 'Auto-retrain not initialized' });
    }
    try {
        const result = await autoRetrain.checkAndRetrain();
        res.json(result);
    } catch (error) {
        res.status(500).json({
            success: false,
            error: error.message || 'Retrain check failed'
        });
    }
});

app.post('/api/retrain/manual', async (req, res) => {
    if (!autoRetrain) {
        return res.status(503).json({ error: 'Auto-retrain not initialized' });
    }
    try {
        console.log('🚀 Manual retrain triggered via API');
        const result = await autoRetrain.forceRetrain();
        res.json(result);
    } catch (error) {
        res.status(500).json({
            success: false,
            error: error.message || 'Manual retrain failed'
        });
    }
});

app.get('/api/training/data', (req, res) => {
    res.json({
        success: true,
        total_samples: trainingDataQueue.length,
        samples: trainingDataQueue,
        csv_file: TRAINING_DATA_FILE,
        csv_exists: fs.existsSync(TRAINING_DATA_FILE)
    });
});

app.get('/api/training/stats', (req, res) => {
    const needsWaterCount = trainingDataQueue.filter(d => d.needs_water === 1).length;
    const noWaterCount = trainingDataQueue.filter(d => d.needs_water === 0).length;
    
    let csvSampleCount = 0;
    if (fs.existsSync(TRAINING_DATA_FILE)) {
        const content = fs.readFileSync(TRAINING_DATA_FILE, 'utf8');
        const lines = content.split('\n').filter(line => line.trim() !== '');
        csvSampleCount = Math.max(0, lines.length - 1);
    }
    
    res.json({
        success: true,
        memory_samples: trainingDataQueue.length,
        csv_samples: csvSampleCount,
        class_distribution: {
            needs_water: needsWaterCount,
            no_water: noWaterCount
        },
        csv_file: TRAINING_DATA_FILE,
        ready_for_training: csvSampleCount >= systemConfig.auto_retrain_min_samples
    });
});

app.post('/api/training/export', (req, res) => {
    try {
        const jsonFile = exportTrainingDataJSON();
        res.json({
            success: true,
            message: 'Training data exported',
            samples_exported: trainingDataQueue.length,
            csv_file: TRAINING_DATA_FILE,
            json_file: jsonFile
        });
    } catch (error) {
        res.status(500).json({
            success: false,
            error: 'Export failed',
            message: error.message
        });
    }
});

app.post('/api/training/clear', (req, res) => {
    trainingDataQueue = [];
    console.log('🗑️  Training data queue cleared');
    res.json({
        success: true,
        message: 'Training data cleared'
    });
});

app.get('/api/training/download/csv', (req, res) => {
    if (!fs.existsSync(TRAINING_DATA_FILE)) {
        return res.status(404).json({ error: 'No training data file found' });
    }
    res.download(TRAINING_DATA_FILE, 'ai_training_data.csv');
});

// START SERVER
async function startServer() {
    await loadMLModel();
    
    if (!fs.existsSync(TRAINING_DATA_FILE)) {
        const header = 'moisture,hour,days_since_water,temperature,air_humidity,needs_water\n';
        fs.writeFileSync(TRAINING_DATA_FILE, header);
        console.log('📝 Created training data file');
    }
    
    app.listen(PORT, '0.0.0.0', async () => {
        console.log('\n' + '='.repeat(60));
        console.log('🌱 Smart Plant Control - Auto-Retrain System');
        console.log('='.repeat(60));
        console.log(`📡 Server: http://localhost:${PORT}`);
        console.log(`🤖 Gemini AI: ${genAI ? '✅' : '⚠️'}`);
        console.log(`🔄 AI→ML Feedback: ${systemConfig.ai_to_ml_feedback ? '✅' : '⚠️'}`);
        console.log(`🤖 Auto-Retrain: ${systemConfig.auto_retrain_enabled ? '✅' : '⚠️'}`);
        console.log('='.repeat(60));
        
        setTimeout(async () => {
            await loadModelAfterServerStart();
            
            if (systemConfig.auto_retrain_enabled) {
                initializeAutoRetrain();
            }
            
            console.log('\n🎉 System ready!\n');
        }, 1000);
    });
}

startServer();

process.on('SIGINT', () => {
    console.log('\n🛑 Shutting down...');
    
    if (trainingDataQueue.length > 0) {
        exportTrainingDataJSON();
        console.log(`💾 Saved ${trainingDataQueue.length} training samples`);
    }
    
    if (autoRetrain) {
        autoRetrain.stop();
    }
    
    mqttClient.end();
    process.exit(0);
});