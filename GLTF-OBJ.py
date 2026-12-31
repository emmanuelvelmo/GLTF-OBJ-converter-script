import base64  # Codificación y decodificación de búferes binarios en base64
import json  # Lectura y generación de estructura JSON de archivos glTF
import pathlib  # Manejo moderno de rutas de archivos y directorios
import numpy  # Operaciones matriciales con vértices e índices

# VARIABLES GLOBALES
ruta_script = pathlib.Path(__file__).parent  # Directorio donde se ubica el script
carpeta_salida_obj = ruta_script / "OBJ"  # Carpeta de destino para archivos .obj
carpeta_salida_gltf = ruta_script / "GLTF"  # Carpeta de destino para archivos .gltf


# FUNCIONES GLTF -> OBJ
# Extrae vértices, objetos/mallas e índices desde un archivo glTF 2.0 autocontenido
def leer_datos_gltf(ruta_gltf):
    with ruta_gltf.open("r", encoding="utf-8") as archivo_abierto:
        datos_gltf = json.load(archivo_abierto)

    uri_buffer = datos_gltf["buffers"][0]["uri"]
    datos_base64 = uri_buffer.split(",", 1)[1]
    buffer_binario = base64.b64decode(datos_base64)

    accessors = datos_gltf["accessors"]
    buffer_views = datos_gltf["bufferViews"]
    meshes = datos_gltf["meshes"]
    nodes = datos_gltf.get("nodes", [])

    # Mapear nombres de nodos hacia sus mallas correspondientes
    nombres_mallas = {}
    for nodo in nodes:
        if "mesh" in nodo and "name" in nodo:
            nombres_mallas[nodo["mesh"]] = nodo["name"]

    piezas_extraidas = []

    for idx_mesh, malla in enumerate(meshes):
        nombre_pieza = nombres_mallas.get(idx_mesh, malla.get("name", f"{ruta_gltf.stem}_{idx_mesh + 1}"))

        for idx_prim, primitiva in enumerate(malla["primitives"]):
            acc_pos = accessors[primitiva["attributes"]["POSITION"]]
            acc_ind = accessors[primitiva["indices"]]

            view_pos = buffer_views[acc_pos["bufferView"]]
            view_ind = buffer_views[acc_ind["bufferView"]]

            offset_pos = view_pos.get("byteOffset", 0) + acc_pos.get("byteOffset", 0)
            offset_ind = view_ind.get("byteOffset", 0) + acc_ind.get("byteOffset", 0)

            vertices = numpy.frombuffer(
                buffer_binario,
                dtype=numpy.float32,
                count=acc_pos["count"] * 3,
                offset=offset_pos
            ).reshape((acc_pos["count"], 3))

            tipo_indice = numpy.uint32 if acc_ind["componentType"] == 5125 else numpy.uint16
            indices = numpy.frombuffer(
                buffer_binario,
                dtype=tipo_indice,
                count=acc_ind["count"],
                offset=offset_ind
            ).reshape((-1, 3))

            nombre_final = nombre_pieza if idx_prim == 0 else f"{nombre_pieza}_{idx_prim + 1}"
            piezas_extraidas.append((nombre_final, vertices, indices))

    return piezas_extraidas


# Exporta la geometría extraída a un archivo Wavefront .obj limpio
def convertir_gltf_a_obj(ruta_gltf, carpeta_destino):
    try:
        piezas = leer_datos_gltf(ruta_gltf)
        if not piezas:
            return False

        lineas_obj = []
        desplazamiento_vertices = 1  # El formato OBJ utiliza índices base 1

        for nombre_pieza, vertices, indices in piezas:
            lineas_obj.append(f"o {nombre_pieza}")

            for vert_x, vert_y, vert_z in vertices:
                lineas_obj.append(f"v {vert_x:.6f} {vert_y:.6f} {vert_z:.6f}")

            for idx_0, idx_1, idx_2 in indices:
                lineas_obj.append(
                    f"f {int(idx_0) + desplazamiento_vertices} "
                    f"{int(idx_1) + desplazamiento_vertices} "
                    f"{int(idx_2) + desplazamiento_vertices}"
                )

            desplazamiento_vertices += len(vertices)

        carpeta_destino.mkdir(parents=True, exist_ok=True)
        ruta_obj = carpeta_destino / f"{ruta_gltf.stem}.obj"

        with ruta_obj.open("w", encoding="utf-8") as archivo_obj:
            archivo_obj.write("\n".join(lineas_obj) + "\n")

        return True

    except Exception as error:
        print(f"Error en {ruta_gltf.name}: {error}")
        return False


# FUNCIONES OBJ -> GLTF
# Lee vértices, caras y objetos/grupos internos conservando la orientación 3D original
def leer_datos_obj(ruta_obj):
    vertices_globales = []
    objetos_dict = {}
    objeto_actual = ruta_obj.stem

    with ruta_obj.open("r", encoding="utf-8") as archivo_abierto:
        for linea in archivo_abierto:
            linea = linea.strip()
            if not linea or linea.startswith("#"):
                continue

            partes = linea.split()
            tipo = partes[0]

            if tipo == "v":
                vertices_globales.append([float(partes[1]), float(partes[2]), float(partes[3])])

            elif tipo in ("o", "g"):
                nombre_leido = linea[2:].strip()
                if nombre_leido:
                    objeto_actual = nombre_leido

            elif tipo == "f":
                indices_cara = []
                total_v = len(vertices_globales)
                for token in partes[1:]:
                    idx_str = token.split("/")[0]
                    idx_val = int(idx_str)
                    indices_cara.append(idx_val - 1 if idx_val > 0 else total_v + idx_val)

                if len(indices_cara) >= 3:
                    objetos_dict.setdefault(objeto_actual, [])
                    for i in range(1, len(indices_cara) - 1):
                        i0, i1, i2 = indices_cara[0], indices_cara[i], indices_cara[i + 1]
                        objetos_dict[objeto_actual].extend([i0, i1, i2])

    return vertices_globales, objetos_dict


# Genera y guarda un archivo glTF 2.0 con material neutro de doble cara
def convertir_obj_a_gltf(ruta_obj, carpeta_destino):
    try:
        vertices_globales, objetos_dict = leer_datos_obj(ruta_obj)
        if not vertices_globales or not objetos_dict:
            return False

        arreglo_vertices = numpy.array(vertices_globales, dtype=numpy.float32)
        min_coords = arreglo_vertices.min(axis=0).tolist()
        max_coords = arreglo_vertices.max(axis=0).tolist()

        bytes_vertices = arreglo_vertices.tobytes()
        relleno_vertices = (4 - (len(bytes_vertices) % 4)) % 4
        bytes_vertices_alineados = bytes_vertices + (b"\x00" * relleno_vertices)

        buffer_partes = [bytes_vertices_alineados]
        offset_actual = len(bytes_vertices_alineados)

        buffer_views = [{
            "buffer": 0,
            "byteOffset": 0,
            "byteLength": len(bytes_vertices),
            "target": 34962
        }]

        accessors = [{
            "bufferView": 0,
            "byteOffset": 0,
            "componentType": 5126,
            "count": len(arreglo_vertices),
            "type": "VEC3",
            "min": min_coords,
            "max": max_coords
        }]

        meshes = []
        nodes = []

        for nombre_obj, indices_lista in objetos_dict.items():
            if not indices_lista:
                continue

            arreglo_indices = numpy.array(indices_lista, dtype=numpy.uint32)
            bytes_indices = arreglo_indices.tobytes()
            relleno_indices = (4 - (len(bytes_indices) % 4)) % 4
            bytes_indices_alineados = bytes_indices + (b"\x00" * relleno_indices)

            idx_buffer_view = len(buffer_views)
            buffer_views.append({
                "buffer": 0,
                "byteOffset": offset_actual,
                "byteLength": len(bytes_indices),
                "target": 34963
            })

            idx_accessor = len(accessors)
            accessors.append({
                "bufferView": idx_buffer_view,
                "byteOffset": 0,
                "componentType": 5125,
                "count": len(arreglo_indices),
                "type": "SCALAR"
            })

            idx_mesh = len(meshes)
            meshes.append({
                "name": nombre_obj,
                "primitives": [{
                    "attributes": {"POSITION": 0},
                    "indices": idx_accessor,
                    "material": 0
                }]
            })

            nodes.append({
                "name": nombre_obj,
                "mesh": idx_mesh
            })

            buffer_partes.append(bytes_indices_alineados)
            offset_actual += len(bytes_indices_alineados)

        if not nodes:
            return False

        buffer_binario = b"".join(buffer_partes)
        uri_base64 = "data:application/octet-stream;base64," + base64.b64encode(buffer_binario).decode("ascii")

        datos_gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": list(range(len(nodes)))}],
            "nodes": nodes,
            "meshes": meshes,
            "materials": [{
                "doubleSided": True,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.8, 0.8, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.5
                }
            }],
            "buffers": [{"uri": uri_base64, "byteLength": len(buffer_binario)}],
            "bufferViews": buffer_views,
            "accessors": accessors
        }

        carpeta_destino.mkdir(parents=True, exist_ok=True)
        ruta_gltf = carpeta_destino / f"{ruta_obj.stem}.gltf"
        with ruta_gltf.open("w", encoding="utf-8") as archivo_abierto:
            json.dump(datos_gltf, archivo_abierto, separators=(",", ":"))

        return True

    except Exception as error:
        print(f"Error en {ruta_obj.name}: {error}")
        return False


# PROCESAMIENTO DE DIRECTORIOS
def procesar_directorio(directorio_entrada, opcion_conversion):
    contador_modelos = 0
    print("-" * 36)
    ruta_origen = pathlib.Path(directorio_entrada)

    if opcion_conversion == "1":
        for archivo_iter in ruta_origen.glob("*.gltf"):
            if archivo_iter.is_file():
                if convertir_gltf_a_obj(archivo_iter, carpeta_salida_obj):
                    print(f"{archivo_iter.name} -> OBJ/{archivo_iter.stem}.obj")
                    contador_modelos += 1
    elif opcion_conversion == "2":
        for archivo_iter in ruta_origen.glob("*.obj"):
            if archivo_iter.is_file():
                if convertir_obj_a_gltf(archivo_iter, carpeta_salida_gltf):
                    print(f"{archivo_iter.name} -> GLTF/{archivo_iter.stem}.gltf")
                    contador_modelos += 1
    if contador_modelos == 0:
        print("No files processed")
    print("-" * 36 + "\n")

# PUNTO DE PARTIDA

while True:
    # Solicitar modo de conversión
    while True:
        print("Select conversion mode:")
        print("1. glTF -> OBJ")
        print("2. OBJ -> glTF")
        opcion_usuario = input("Option (1 or 2): ").strip()
        if opcion_usuario in ("1", "2"):
            break
        print("Wrong option\n")
    # Solicitar directorio de entrada
    while True:
        directorio_entrada = input("Enter directory: ").strip('"')
        if not pathlib.Path(directorio_entrada).exists():
            print("Wrong directory\n")
        else:
            break
    procesar_directorio(directorio_entrada, opcion_usuario)