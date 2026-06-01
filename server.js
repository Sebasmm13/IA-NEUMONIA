const express = require('express');
const path = require('path');
const app = express();
const port = 3000;

// Servir archivos estáticos del directorio actual
app.use(express.static(__dirname));

app.listen(port, () => {
    console.log(`\n=========================================`);
    console.log(`🚀 Servidor local iniciado correctamente.`);
    console.log(`👉 Abre http://localhost:${port} en tu navegador`);
    console.log(`=========================================\n`);
});
