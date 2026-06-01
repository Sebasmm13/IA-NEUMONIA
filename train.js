const tf = require('@tensorflow/tfjs-node');
const fs = require('fs');
const path = require('path');

const IMAGE_SIZE = 128;
const MAX_IMAGES_PER_CLASS = 300; // Limitamos para evitar OOM y hacer entrenamiento más rápido
const BASE_PATH = path.join(__dirname, '..', 'chest_xray', 'train');

function getFiles(dir) {
    if (!fs.existsSync(dir)) return [];
    return fs.readdirSync(dir)
             .filter(f => f.endsWith('.jpeg') || f.endsWith('.jpg') || f.endsWith('.png'))
             .map(f => path.join(dir, f));
}

function processImage(filePath) {
    const imageBuffer = fs.readFileSync(filePath);
    return tf.tidy(() => {
        // Decodificar imagen JPEG
        let tensor = tf.node.decodeImage(imageBuffer, 1); // 1 canal (escala de grises)
        // Redimensionar a 128x128
        const resized = tf.image.resizeBilinear(tensor, [IMAGE_SIZE, IMAGE_SIZE]);
        // Normalizar 0-1
        const normalized = resized.div(tf.scalar(255.0));
        return normalized;
    });
}

// Mezclar array aleatoriamente
function shuffle(array) {
    for (let i = array.length - 1; i > 0; i--) {
        const j = Math.floor(Math.random() * (i + 1));
        [array[i], array[j]] = [array[j], array[i]];
    }
    return array;
}

async function run() {
    console.log("Cargando rutas de imágenes...");
    let normalFiles = getFiles(path.join(BASE_PATH, 'NORMAL'));
    let anomalyFiles = getFiles(path.join(BASE_PATH, 'PNEUMONIA'));
    
    // Mezclar y tomar subconjunto
    normalFiles = shuffle(normalFiles).slice(0, MAX_IMAGES_PER_CLASS);
    anomalyFiles = shuffle(anomalyFiles).slice(0, MAX_IMAGES_PER_CLASS);
    
    console.log(`Usando ${normalFiles.length} imágenes NORMALES y ${anomalyFiles.length} de NEUMONÍA.`);

    const allFiles = [];
    const allLabels = [];
    
    normalFiles.forEach(f => { allFiles.push(f); allLabels.push(0); });
    anomalyFiles.forEach(f => { allFiles.push(f); allLabels.push(1); });
    
    // Mezclar todo el conjunto combinado
    const combined = allFiles.map((f, i) => ({ f, l: allLabels[i] }));
    shuffle(combined);
    
    console.log("Preprocesando tensores...");
    const xsArray = [];
    const ysArray = [];
    
    for (let i = 0; i < combined.length; i++) {
        xsArray.push(processImage(combined[i].f));
        ysArray.push(combined[i].l);
        if ((i + 1) % 50 === 0) console.log(`Procesadas ${i + 1} de ${combined.length}`);
    }
    
    const xs = tf.stack(xsArray);
    const ys = tf.tensor1d(ysArray, 'int32');
    
    console.log("Construyendo modelo CNN...");
    const model = tf.sequential();
    model.add(tf.layers.conv2d({ inputShape: [IMAGE_SIZE, IMAGE_SIZE, 1], filters: 16, kernelSize: 3, activation: 'relu', padding: 'same' }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2 }));
    model.add(tf.layers.conv2d({ filters: 32, kernelSize: 3, activation: 'relu', padding: 'same' }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2 }));
    model.add(tf.layers.conv2d({ filters: 64, kernelSize: 3, activation: 'relu', padding: 'same' }));
    model.add(tf.layers.maxPooling2d({ poolSize: 2, strides: 2 }));
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({ units: 64, activation: 'relu' }));
    model.add(tf.layers.dropout({ rate: 0.5 }));
    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));
    
    model.compile({ optimizer: tf.train.adam(0.001), loss: 'binaryCrossentropy', metrics: ['accuracy'] });
    model.summary();
    
    console.log("Iniciando entrenamiento (5 épocas)...");
    await model.fit(xs, ys, {
        epochs: 5,
        batchSize: 32,
        validationSplit: 0.2, // Separar un 20% para validación interna
        shuffle: true
    });
    
    console.log("Entrenamiento completado. Guardando modelo...");
    await model.save('file://' + path.join(__dirname, 'model'));
    console.log("Modelo guardado correctamente en ./model");
}

run().catch(console.error);
