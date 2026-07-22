# Actividad de Clase: Analizando Agentes de IA con Hugging Face Spaces

## Objetivo

Explorar aplicaciones reales de Inteligencia Artificial en **Hugging
Face Spaces** y analizarlas desde la perspectiva de los **agentes
racionales**.

Al finalizar la actividad, los estudiantes deberán ser capaces de:

-   Identificar los componentes **PEAS** de un agente.
-   Clasificar las propiedades del entorno.
-   Proponer qué tipo de programa de agente podría implementarse detrás
    del sistema.
-   Justificar sus respuestas.

------------------------------------------------------------------------

## Instrucciones

1.  Ingresen a **https://huggingface.co/spaces**.
2.  Exploren diferentes Spaces.
3.  Seleccionen uno que les parezca interesante.
4.  Interactúen con el sistema durante algunos minutos.
5.  Completen la siguiente ficha de análisis.

------------------------------------------------------------------------

# Ficha de análisis

## 1. Nombre del Space

**Nombre:** 🎨 Omni Editor 2.0

**Enlace:** https://huggingface.co/spaces/selfit-camera/Omni-Image-Editor

------------------------------------------------------------------------

## 2. ¿Qué hace el agente?

El agente es un editor de imagenes con capacidad de editar una imagen o varias al tiempo, generar imagenes a partir de texto, mejorar resoluciones y remover marcas de agua.

------------------------------------------------------------------------

## 3. Análisis PEAS

  Elemento          Respuesta
  ----------------- ----------------------------------------------------
  **Performance**  
  ¿Qué significa que el agente haga bien su trabajo? 
  Que retorne la imagen requerida por el prompt del usuario satisfactoriamente, la velocidad en la cual procesa las imagenes.
  **Environment**   
  ¿Con qué interactúa el agente?
  Página web en la que esta hosteado, input del usuario(imagenes y texto)
  **Actuators**     
  ¿Qué acciones produce?
  
  
  **Sensors**       
  ¿Qué información recibe como entrada?
  Prompts de texto e imagenes.

------------------------------------------------------------------------

## 4. Clasificación del entorno

Complete la siguiente tabla y justifique brevemente cada respuesta.

  Propiedad      Clasificación     Justificación
  -------------- ----------------- ---------------
  Observable     Total              El agente tiene acceso a la información o contexto completo al necesitar solo la imagen a editar y un prompt.
  Determinista   No                 Para una misma imagen y un mismo prompt el resultado puede ser diferente.
  Episódico      Sí                 Cada interaccion con el agente es independiente de la anterior.
  Estático       Sí                 El entorno se mantiene estable.
  Discreto       Sí                 Una vez completada la tarea, el agente pierde el contexto de la interacción pasada.
  Conocido       No                 EL agente no da explicación de su razonamiento.
    
------------------------------------------------------------------------

## 5. ¿Qué tipo de programa de agente creen que es?

Seleccione la opción que consideren más adecuada y explique por qué.

-   Agente de reflejo simple
-   Agente basado en modelo
-   Agente basado en objetivos
-   Agente basado en utilidad
-   Agente con aprendizaje

**Agente de reflejo simple:** Ya que no reflexiona sobre el entorno, solo refleja en la imagen generada lo que le fue pedido por el usuario.

------------------------------------------------------------------------

# Discusión en clase

Después de las presentaciones, discutiremos preguntas como:

-   ¿Dos Spaces diferentes pueden compartir el mismo tipo de entorno?
-   ¿Es posible saber con certeza qué tipo de agente implementa un Space
    únicamente observándolo?
-   ¿Qué diferencia existe entre el comportamiento observable de un
    agente y su implementación interna?

------------------------------------------------------------------------

# Reto adicional

Encuentre un Space que pueda clasificarse como:

1.  **Totalmente observable, determinista y episódico.** https://huggingface.co/spaces/baidu/Unlimited-OCR
    Es un extractor de texto de archivos PDF por lo que su entorno solo es el archivo PDF, siempre da el mismo resultado y no necesita guardar contexto a traves de diferentes tareas.
2.  **Parcialmente observable, estocástico y secuencial.** https://huggingface.co/spaces/sensenova/SenseNova-Vision
    Analizador de imagenes, por lo tanto no siempre tiene toda la informacion del entorno para analizar correctamente, lo que puede causar resultados variables y permite ajustar los resultados a traves de prompts              manteniendo el contexto.
   

Justifique su respuesta.

------------------------------------------------------------------------

# Rúbrica (10 puntos)

| Criterio | Puntos |
|-----------|:------:|
| Descripción correcta del Space | 2 |
| Identificación de PEAS | 3 |
| Clasificación del entorno | 3 |
| Justificación del tipo de agente | 2 |
| **Total** | **10** |

------------------------------------------------------------------------


