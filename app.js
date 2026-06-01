// Configuración global
const IMAGE_SIZE = 128; // Reducido a 128x128 para entrenamiento más rápido en navegador
let model;
let trainingData = { xs: null, ys: null };
let normalImages = [];
let anomalyImages = [];

// Elementos del DOM
const elUploadNormal = document.getElementById('upload-normal');
const elUploadAnomaly = document.getElementById('upload-anomaly');
const elCountNormal = document.getElementById('count-normal');
const elCountAnomaly = document.getElementById('count-anomaly');
const btnBuild = document.getElementById('btn-build');
const btnTrain = document.getElementById('btn-train');
const elStatus = document.getElementById('training-status');
const progressBar = document.getElementById('progress-bar');
const progressContainer = document.getElementById('progress-container');

const elUploadTest = document.getElementById('upload-test');
const elPreviewImage = document.getElementById('preview-image');
const elPreviewPlaceholder = document.getElementById('preview-placeholder');
const btnPredict = document.getElementById('btn-predict');
const elResultBox = document.getElementById('prediction-result');
const elResultDiagnosis = document.getElementById('result-diagnosis');
const elResultConfidence = document.getElementById('result-confidence');

// --- 1. MANEJO DE ARCHIVOS --- //
function readImages(files, classLabel, targetArray, updateEl) {
    if (files.length === 0) return;
    
    let loaded = 0;
    updateEl.innerText = `Procesando 0 de ${files.length}...`;
    
    Array.from(files).forEach(file => {
        const img = new Image();
        // createObjectURL es mucho más rápido y consume menos memoria que FileReader
        img.src = URL.createObjectURL(file);
        
        img.onload = () => {
            targetArray.push({ img: img, label: classLabel });
            loaded++;
            
            // Actualizar la interfaz cada 10 imágenes para no saturar el DOM
            if (loaded % 10 === 0 || loaded === files.length) {
                updateEl.innerText = `Cargadas: ${loaded} / ${files.length}`;
            }
            
            if (loaded === files.length) {
                updateEl.innerText = `${targetArray.length} seleccionadas correctamente`;
                checkReadyToTrain();
            }
        };
        
        img.onerror = () => {
            loaded++;
            console.error("Error cargando la imagen: " + file.name);
            if (loaded === files.length) {
                updateEl.innerText = `${targetArray.length} seleccionadas (algunos errores)`;
                checkReadyToTrain();
            }
        }
    });
}

elUploadNormal.addEventListener('change', (e) => {
    readImages(e.target.files, 0, normalImages, elCountNormal);
});

elUploadAnomaly.addEventListener('change', (e) => {
    readImages(e.target.files, 1, anomalyImages, elCountAnomaly);
});

function checkReadyToTrain() {
    if (normalImages.length > 0 && anomalyImages.length > 0 && model) {
        btnTrain.disabled = false;
        elStatus.innerText = "Estado: Modelo construido y datos listos. Puede iniciar el entrenamiento.";
    }
}

// --- 2. PREPROCESAMIENTO --- //
function preprocessImage(imgElement) {
    return tf.tidy(() => {
        // Convertir imagen a tensor [H, W, 3] (se asume RGB para evitar errores de canvas)
        let tensor = tf.browser.fromPixels(imgElement);
        
        // Convertir a escala de grises
        // Ponderaciones estándar para convertir RGB a luminancia (escala de grises)
        const rgbWeights = tf.tensor1d([0.2989, 0.5870, 0.1140]);
        tensor = tf.sum(tensor.mul(rgbWeights), 2).expandDims(2); // [H, W, 1]

        // Redimensionar
        const resized = tf.image.resizeBilinear(tensor, [IMAGE_SIZE, IMAGE_SIZE]);
        
        // Normalizar a 0-1
        const normalized = resized.div(tf.scalar(255.0));
        
        return normalized;
    });
}

function prepareDataset() {
    elStatus.innerText = "Estado: Preprocesando imágenes (convirtiendo a tensores)...";
    const allData = [...normalImages, ...anomalyImages];
    // Mezclar datos aleatoriamente
    tf.util.shuffle(allData);

    return tf.tidy(() => {
        const imageTensors = [];
        const labelTensors = [];

        allData.forEach(item => {
            imageTensors.push(preprocessImage(item.img));
            labelTensors.push(item.label);
        });

        // Crear tensores empaquetados
        const xs = tf.stack(imageTensors); // [N, 128, 128, 1]
        const ys = tf.tensor1d(labelTensors, 'int32'); // [N]

        return { xs, ys };
    });
}

// --- 3. CONSTRUCCIÓN DEL MODELO --- //
btnBuild.addEventListener('click', () => {
    model = tf.sequential();

    // Capa Convolucional 1
    model.add(tf.layers.conv2d({
        inputShape: [IMAGE_SIZE, IMAGE_SIZE, 1],
        filters: 16,
        kernelSize: 3,
        activation: 'relu',
        padding: 'same'
    }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2 }));

    // Capa Convolucional 2
    model.add(tf.layers.conv2d({
        filters: 32,
        kernelSize: 3,
        activation: 'relu',
        padding: 'same'
    }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2 }));
    
    // Capa Convolucional 3
    model.add(tf.layers.conv2d({
        filters: 64,
        kernelSize: 3,
        activation: 'relu',
        padding: 'same'
    }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2 }));

    // Aplanamiento
    model.add(tf.layers.flatten());

    // Capa Densa
    model.add(tf.layers.dense({ units: 64, activation: 'relu' }));
    model.add(tf.layers.dropout({ rate: 0.5 }));

    // Capa Salida Binaria (0 = Normal, 1 = Neumonia)
    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));

    // Compilar
    model.compile({
        optimizer: tf.train.adam(0.001),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
    });

    elStatus.innerText = "Estado: Modelo construido exitosamente.";
    btnBuild.disabled = true;
    
    // Abrir visor de tfjs-vis
    tfvis.show.modelSummary({ name: 'Arquitectura del Modelo CNN' }, model);
    
    checkReadyToTrain();
});

// --- 4. ENTRENAMIENTO --- //
btnTrain.addEventListener('click', async () => {
    btnTrain.disabled = true;
    progressContainer.classList.remove('hidden');
    
    // Preparar el dataset
    const { xs, ys } = prepareDataset();
    
    elStatus.innerText = "Estado: Entrenando el modelo...";
    
    const epochs = 10;
    const batchSize = Math.min(32, normalImages.length + anomalyImages.length);

    await model.fit(xs, ys, {
        batchSize: batchSize,
        epochs: epochs,
        shuffle: true,
        validationSplit: 0.2, // 20% para validar
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                const p = ((epoch + 1) / epochs) * 100;
                progressBar.style.width = p + "%";
                elStatus.innerText = `Estado: Época ${epoch + 1}/${epochs} - Loss: ${logs.loss.toFixed(4)} - Acc: ${(logs.acc * 100).toFixed(2)}%`;
            }
        }
    });

    // Liberar memoria de entrenamiento
    xs.dispose();
    ys.dispose();

    elStatus.innerText = "Estado: ¡Entrenamiento Finalizado! Listo para predecir.";
    elStatus.style.color = "var(--accent-color)";
    btnPredict.disabled = false;
    btnSave.classList.remove('hidden');
});

// --- 4.5. GUARDAR Y CARGAR MODELO --- //
const btnSave = document.getElementById('btn-save');
const elUploadModel = document.getElementById('upload-model');

btnSave.addEventListener('click', async () => {
    if (!model) return;
    await model.save('downloads://modelo-cnn-neumonia');
    alert("Modelo descargado. Obtendrás un archivo .json y un archivo .bin en tus Descargas.");
});

elUploadModel.addEventListener('change', async (e) => {
    const files = e.target.files;
    if (files.length !== 2) {
        alert("Debes seleccionar exactamente los 2 archivos generados: el .json y el .bin al mismo tiempo.");
        return;
    }
    
    try {
        elStatus.innerText = "Estado: Cargando modelo preentrenado...";
        model = await tf.loadLayersModel(tf.io.browserFiles(files));
        
        // Es necesario compilar el modelo de nuevo al cargarlo en algunos casos para evaluar
        model.compile({ optimizer: 'adam', loss: 'binaryCrossentropy', metrics: ['accuracy'] });
        
        elStatus.innerText = "Estado: ¡Modelo cargado exitosamente! Listo para predecir.";
        elStatus.style.color = "var(--accent-color)";
        btnBuild.disabled = true;
        btnTrain.disabled = true;
        btnPredict.disabled = false;
    } catch (err) {
        console.error(err);
        alert("Error al cargar el modelo. Revisa la consola.");
    }
});

// --- 5. PREDICCIÓN --- //
let testImageElement = null;

elUploadTest.addEventListener('change', (e) => {
    if (e.target.files.length === 0) return;
    const file = e.target.files[0];
    const reader = new FileReader();
    
    reader.onload = (ev) => {
        elPreviewPlaceholder.classList.add('hidden');
        elPreviewImage.classList.remove('hidden');
        elPreviewImage.src = ev.target.result;
        
        testImageElement = new Image();
        testImageElement.src = ev.target.result;
        
        elResultBox.classList.add('hidden'); // Ocultar resultado anterior
        if (model && btnTrain.disabled) {
            btnPredict.disabled = false;
        }
    };
    reader.readAsDataURL(file);
});

btnPredict.addEventListener('click', async () => {
    if (!testImageElement || !model) return;
    
    // Preprocesar imagen
    const tensor = preprocessImage(testImageElement);
    const batchedTensor = tensor.expandDims(0); // [1, 128, 128, 1]
    
    // Predecir
    const prediction = await model.predict(batchedTensor).data();
    const prob = prediction[0]; // Probabilidad de clase 1 (Neumonía)
    
    // Liberar tensores
    tensor.dispose();
    batchedTensor.dispose();
    
    // Mostrar resultados
    elResultBox.classList.remove('hidden', 'result-normal', 'result-anomaly');
    
    if (prob > 0.5) {
        elResultDiagnosis.innerText = "🔴 Diagnóstico: NEUMONÍA";
        elResultConfidence.innerText = `Confianza: ${(prob * 100).toFixed(2)}%`;
        elResultBox.classList.add('result-anomaly');
    } else {
        elResultDiagnosis.innerText = "🟢 Diagnóstico: NORMAL";
        elResultConfidence.innerText = `Confianza: ${((1 - prob) * 100).toFixed(2)}%`;
        elResultBox.classList.add('result-normal');
    }
});

// --- 6. AUTO-CARGA DEL MODELO DESDE EL SERVIDOR --- //
window.addEventListener('load', async () => {
    try {
        elStatus.innerText = "Estado: Buscando modelo en el servidor...";
        // Intentar cargar directamente desde la carpeta "model" del servidor
        model = await tf.loadLayersModel('./model/modelo-cnn-neumonia.json');
        model.compile({ optimizer: 'adam', loss: 'binaryCrossentropy', metrics: ['accuracy'] });
        
        elStatus.innerText = "Estado: ¡Modelo cargado desde el servidor! Listo para predecir.";
        elStatus.style.color = "var(--accent-color)";
        
        // Deshabilitar botones de entrenamiento porque ya está entrenado
        btnBuild.disabled = true;
        btnTrain.disabled = true;
        btnPredict.disabled = false;
        btnSave.classList.add('hidden');
        
        // Ocultar la sección de cargar modelo manual ya que cargó automático
        document.getElementById('upload-model').parentElement.classList.add('hidden');
        
    } catch (e) {
        console.log("No se encontró un modelo preentrenado en el servidor, esperando a que el usuario lo entrene.");
        elStatus.innerText = "Estado: Esperando datos para entrenar...";
    }
});
