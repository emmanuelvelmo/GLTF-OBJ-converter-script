import base64 # Codificación y decodificación de búferes binarios en base64
import json # Lectura y generación de estructura JSON de archivos GLTF
import math # Validación de valores finitos (NaN / inf)
import pathlib # Manejo moderno de rutas de archivos y directorios
import shutil # Copia de archivos de texturas manteniendo estructura
import urllib.parse # Decodificación de rutas URI codificadas en URL
import numpy # Operaciones matriciales con vértices, normales e índices

# VARIABLES GLOBALES
ruta_script = pathlib.Path(__file__).parent # Directorio donde se ubica el script
carpeta_salida_obj = ruta_script / "OBJ" # Carpeta de destino para archivos OBJ
carpeta_salida_gltf = ruta_script / "GLTF" # Carpeta de destino para archivos GLTF

# FUNCIONES
# Calcula normales suaves promediadas por vértice para mallas triangulares
def calcular_normales_suaves(vertices_arr, indices_arr):
    normales_arr = numpy.zeros_like(vertices_arr, dtype = numpy.float32) # Arreglo acumulador de normales

    # Obtener coordenadas de los tres vértices de cada triángulo
    tri_v0 = vertices_arr[indices_arr[:, 0]]
    tri_v1 = vertices_arr[indices_arr[:, 1]]
    tri_v2 = vertices_arr[indices_arr[:, 2]]

    # Calcular producto cruz de aristas para obtener normal de cada cara
    normales_caras = numpy.cross(tri_v1 - tri_v0, tri_v2 - tri_v0)

    # Acumular normales de caras en sus vértices correspondientes
    numpy.add.at(normales_arr, indices_arr[:, 0], normales_caras)
    numpy.add.at(normales_arr, indices_arr[:, 1], normales_caras)
    numpy.add.at(normales_arr, indices_arr[:, 2], normales_caras)

    # Normalizar vectores resultantes evitando división por cero
    magnitudes_arr = numpy.linalg.norm(normales_arr, axis = 1, keepdims = True)
    magnitudes_arr[magnitudes_arr == 0] = 1.0

    return normales_arr / magnitudes_arr

# Extrae vértices, normales, coordenadas UV, materiales, texturas e índices desde un archivo GLTF 2.0
def leer_datos_gltf(ruta_gltf):
    # Abrir y cargar estructura JSON del archivo GLTF
    with ruta_gltf.open("r", encoding = "utf-8") as archivo_abierto:
        datos_gltf = json.load(archivo_abierto)

    # Leer búfer binario desde base64 o desde archivo externo .bin
    uri_buffer = datos_gltf["buffers"][0]["uri"]

    if uri_buffer.startswith("data:"):
        datos_base64 = uri_buffer.split(",", 1)[1]
        buffer_binario = base64.b64decode(datos_base64)
    else:
        ruta_bin = ruta_gltf.parent / urllib.parse.unquote(uri_buffer)

        with ruta_bin.open("rb") as archivo_bin:
            buffer_binario = archivo_bin.read()

    accessors_lista = datos_gltf["accessors"] # Lista de descriptores de datos
    buffer_views_lista = datos_gltf["bufferViews"] # Lista de vistas de búfer
    meshes_lista = datos_gltf["meshes"] # Lista de mallas 3D
    nodes_lista = datos_gltf.get("nodes", []) # Lista de nodos de escena
    materials_lista = datos_gltf.get("materials", []) # Lista de materiales
    textures_lista = datos_gltf.get("textures", []) # Lista de texturas
    images_lista = datos_gltf.get("images", []) # Lista de imágenes de textura

    nombres_mallas = {} # Diccionario para mapear nombres de nodos a mallas

    # Mapear nombres de nodos hacia sus mallas correspondientes
    for nodo_iter in nodes_lista:
        if "mesh" in nodo_iter and "name" in nodo_iter:
            nombres_mallas[nodo_iter["mesh"]] = nodo_iter["name"]

    piezas_extraidas = [] # Lista final de piezas geométricas y sus texturas

    # Recorrer cada malla y sus primitivas
    for idx_mesh, malla_iter in enumerate(meshes_lista):
        nombre_pieza = nombres_mallas.get(idx_mesh, malla_iter.get("name", f"{ruta_gltf.stem}_{idx_mesh + 1}"))

        for idx_prim, primitiva_iter in enumerate(malla_iter["primitives"]):
            acc_pos = accessors_lista[primitiva_iter["attributes"]["POSITION"]] # Descriptor de posiciones
            acc_ind = accessors_lista[primitiva_iter["indices"]] # Descriptor de índices

            view_pos = buffer_views_lista[acc_pos["bufferView"]] # Vista de búfer de posiciones
            view_ind = buffer_views_lista[acc_ind["bufferView"]] # Vista de búfer de índices

            # Calcular desplazamientos exactos en bytes
            offset_pos = view_pos.get("byteOffset", 0) + acc_pos.get("byteOffset", 0)
            offset_ind = view_ind.get("byteOffset", 0) + acc_ind.get("byteOffset", 0)

            # Extraer arreglo numérico de vértices
            vertices_arr = numpy.frombuffer(buffer_binario, dtype = numpy.float32, count = acc_pos["count"] * 3, offset = offset_pos).reshape((acc_pos["count"], 3))

            # Determinar tipo de dato para los índices y extraer arreglo
            tipo_indice = numpy.uint32 if acc_ind["componentType"] == 5125 else numpy.uint16
            indices_arr = numpy.frombuffer(buffer_binario, dtype = tipo_indice, count = acc_ind["count"], offset = offset_ind).reshape((-1, 3))

            # Extraer normales si existen o calcular normales suaves
            if "NORMAL" in primitiva_iter["attributes"]:
                acc_norm = accessors_lista[primitiva_iter["attributes"]["NORMAL"]]
                view_norm = buffer_views_lista[acc_norm["bufferView"]]
                offset_norm = view_norm.get("byteOffset", 0) + acc_norm.get("byteOffset", 0)
                normales_arr = numpy.frombuffer(buffer_binario, dtype = numpy.float32, count = acc_norm["count"] * 3, offset = offset_norm).reshape((acc_norm["count"], 3))
            else:
                normales_arr = calcular_normales_suaves(vertices_arr, indices_arr)

            # Extraer coordenadas UV si existen en la primitiva
            uvs_arr = None

            if "TEXCOORD_0" in primitiva_iter["attributes"]:
                acc_uv = accessors_lista[primitiva_iter["attributes"]["TEXCOORD_0"]]
                view_uv = buffer_views_lista[acc_uv["bufferView"]]
                offset_uv = view_uv.get("byteOffset", 0) + acc_uv.get("byteOffset", 0)
                uvs_arr = numpy.frombuffer(buffer_binario, dtype = numpy.float32, count = acc_uv["count"] * 2, offset = offset_uv).reshape((acc_uv["count"], 2))

                # Invertir eje V para compatibilidad con el estándar OBJ
                uvs_arr = numpy.column_stack((uvs_arr[:, 0], 1.0 - uvs_arr[:, 1]))

            # Obtener propiedades del material y textura asociada
            props_material = {"uri_dif": None, "uri_emissive": None, "color_dif": [1.0, 1.0, 1.0], "color_emissive": [0.0, 0.0, 0.0], "metallic": 0.0, "roughness": 1.0, "alpha_mode": "OPAQUE", "double_sided": True}

            if "material" in primitiva_iter:
                mat_dict = materials_lista[primitiva_iter["material"]]
                pbr_dict = mat_dict.get("pbrMetallicRoughness", {})
                base_factor = pbr_dict.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0])
                props_material["color_dif"] = base_factor[:3]
                props_material["metallic"] = pbr_dict.get("metallicFactor", 0.0)
                props_material["roughness"] = pbr_dict.get("roughnessFactor", 1.0)
                props_material["alpha_mode"] = mat_dict.get("alphaMode", "OPAQUE")
                props_material["double_sided"] = mat_dict.get("doubleSided", True)
                props_material["color_emissive"] = mat_dict.get("emissiveFactor", [0.0, 0.0, 0.0])

                if "baseColorTexture" in pbr_dict:
                    idx_tex = pbr_dict["baseColorTexture"]["index"]
                    idx_img = textures_lista[idx_tex]["source"]
                    uri_dif = images_lista[idx_img].get("uri")

                    if uri_dif and not uri_dif.startswith("data:"):
                        props_material["uri_dif"] = urllib.parse.unquote(uri_dif)

                if "emissiveTexture" in mat_dict:
                    idx_tex_em = mat_dict["emissiveTexture"]["index"]
                    idx_img_em = textures_lista[idx_tex_em]["source"]
                    uri_em = images_lista[idx_img_em].get("uri")

                    if uri_em and not uri_em.startswith("data:"):
                        props_material["uri_emissive"] = urllib.parse.unquote(uri_em)

            # Asignar nombre final de la primitiva y guardar en lista
            nombre_final = nombre_pieza if idx_prim == 0 else f"{nombre_pieza}_{idx_prim + 1}"
            piezas_extraidas.append((nombre_final, vertices_arr, normales_arr, uvs_arr, indices_arr, props_material))

    return piezas_extraidas

# Lee vértices, normales, coordenadas UV, caras, objetos y propiedades MTL desde un archivo OBJ
def leer_datos_obj(ruta_obj):
    vertices_globales = [] # Lista de coordenadas de vértices
    normales_globales = [] # Lista de vectores normales
    uvs_globales = [] # Lista de coordenadas UV
    objetos_dict = {} # Diccionario de caras agrupadas por objeto
    materiales_obj = {} # Diccionario que asocia cada objeto con su material
    materiales_mtl = {} # Diccionario con todas las propiedades de cada material MTL
    objeto_actual = ruta_obj.stem # Nombre por defecto del objeto inicial
    material_actual = None # Material activo durante la lectura

    # Abrir y leer archivo OBJ línea por línea
    with ruta_obj.open("r", encoding = "utf-8") as archivo_abierto:
        for linea_iter in archivo_abierto:
            linea_limpia = linea_iter.strip()

            # Ignorar líneas vacías o comentarios
            if not linea_limpia or linea_limpia.startswith("#"):
                continue

            partes_linea = linea_limpia.split()
            tipo_elemento = partes_linea[0]

            # Leer archivo de materiales MTL vinculado con todas sus propiedades
            if tipo_elemento == "mtllib":
                nombre_mtl = linea_limpia[7:].strip()
                ruta_mtl = ruta_obj.parent / nombre_mtl

                if ruta_mtl.exists():
                    mat_leido = None

                    with ruta_mtl.open("r", encoding = "utf-8") as archivo_mtl:
                        for linea_mtl in archivo_mtl:
                            linea_mtl_limpia = linea_mtl.strip()

                            if not linea_mtl_limpia or linea_mtl_limpia.startswith("#"):
                                continue

                            partes_mtl = linea_mtl_limpia.split()
                            clave_mtl = partes_mtl[0]

                            if clave_mtl == "newmtl":
                                mat_leido = linea_mtl_limpia[7:].strip()
                                materiales_mtl[mat_leido] = {"Kd": [1.0, 1.0, 1.0], "Ke": [0.0, 0.0, 0.0], "Ns": 0.0, "Pm": 0.0, "Pr": 1.0, "d": 1.0, "map_Kd": None, "map_Ke": None}

                            elif mat_leido:
                                if clave_mtl == "Kd" and len(partes_mtl) >= 4:
                                    materiales_mtl[mat_leido]["Kd"] = [float(partes_mtl[1]), float(partes_mtl[2]), float(partes_mtl[3])]
                                elif clave_mtl == "Ke" and len(partes_mtl) >= 4:
                                    materiales_mtl[mat_leido]["Ke"] = [float(partes_mtl[1]), float(partes_mtl[2]), float(partes_mtl[3])]
                                elif clave_mtl == "Ns" and len(partes_mtl) >= 2:
                                    ns_val = float(partes_mtl[1])
                                    materiales_mtl[mat_leido]["Ns"] = ns_val
                                    materiales_mtl[mat_leido]["Pr"] = max(0.0, min(1.0, 1.0 - math.sqrt(min(ns_val, 1000.0) / 1000.0)))
                                elif clave_mtl == "Pm" and len(partes_mtl) >= 2:
                                    materiales_mtl[mat_leido]["Pm"] = float(partes_mtl[1])
                                elif clave_mtl == "Pr" and len(partes_mtl) >= 2:
                                    materiales_mtl[mat_leido]["Pr"] = float(partes_mtl[1])
                                elif clave_mtl == "d" and len(partes_mtl) >= 2:
                                    materiales_mtl[mat_leido]["d"] = float(partes_mtl[1])
                                elif clave_mtl == "Tr" and len(partes_mtl) >= 2:
                                    materiales_mtl[mat_leido]["d"] = 1.0 - float(partes_mtl[1])
                                elif clave_mtl == "map_Kd":
                                    materiales_mtl[mat_leido]["map_Kd"] = linea_mtl_limpia[7:].strip()
                                elif clave_mtl == "map_Ke":
                                    materiales_mtl[mat_leido]["map_Ke"] = linea_mtl_limpia[7:].strip()

            # Procesar definición de vértice
            elif tipo_elemento == "v":
                vertices_globales.append([float(partes_linea[1]), float(partes_linea[2]), float(partes_linea[3])])

            # Procesar vector normal de vértice
            elif tipo_elemento == "vn":
                normales_globales.append([float(partes_linea[1]), float(partes_linea[2]), float(partes_linea[3])])

            # Procesar coordenadas de textura UV invirtiendo eje V para GLTF
            elif tipo_elemento == "vt":
                uvs_globales.append([float(partes_linea[1]), 1.0 - float(partes_linea[2])])

            # Procesar definición de objeto o grupo
            elif tipo_elemento in ("o", "g"):
                nombre_leido = linea_limpia[2:].strip()

                if nombre_leido:
                    objeto_actual = nombre_leido

                    if material_actual:
                        materiales_obj[objeto_actual] = material_actual

            # Asignar material activo al objeto actual
            elif tipo_elemento == "usemtl":
                material_actual = linea_limpia[7:].strip()
                materiales_obj[objeto_actual] = material_actual

            # Procesar definición de cara y triangular polígonos
            elif tipo_elemento == "f":
                indices_v_cara = []
                indices_uv_cara = []
                indices_vn_cara = []
                total_v = len(vertices_globales)
                total_uv = len(uvs_globales)
                total_vn = len(normales_globales)

                for token_iter in partes_linea[1:]:
                    sub_partes = token_iter.split("/")
                    idx_v = int(sub_partes[0])
                    indices_v_cara.append(idx_v - 1 if idx_v > 0 else total_v + idx_v)

                    if len(sub_partes) > 1 and sub_partes[1]:
                        idx_uv = int(sub_partes[1])
                        indices_uv_cara.append(idx_uv - 1 if idx_uv > 0 else total_uv + idx_uv)
                    else:
                        indices_uv_cara.append(None)

                    if len(sub_partes) > 2 and sub_partes[2]:
                        idx_vn = int(sub_partes[2])
                        indices_vn_cara.append(idx_vn - 1 if idx_vn > 0 else total_vn + idx_vn)
                    else:
                        indices_vn_cara.append(None)

                if len(indices_v_cara) >= 3:
                    objetos_dict.setdefault(objeto_actual, [])

                    if material_actual and objeto_actual not in materiales_obj:
                        materiales_obj[objeto_actual] = material_actual

                    for iter_val in range(1, len(indices_v_cara) - 1):
                        v0, v1, v2 = indices_v_cara[0], indices_v_cara[iter_val], indices_v_cara[iter_val + 1]
                        uv0, uv1, uv2 = indices_uv_cara[0], indices_uv_cara[iter_val], indices_uv_cara[iter_val + 1]
                        vn0, vn1, vn2 = indices_vn_cara[0], indices_vn_cara[iter_val], indices_vn_cara[iter_val + 1]
                        objetos_dict[objeto_actual].append(((v0, uv0, vn0), (v1, uv1, vn1), (v2, uv2, vn2)))

    return vertices_globales, normales_globales, uvs_globales, objetos_dict, materiales_obj, materiales_mtl

# Exporta la geometría suavizada y sus texturas a un archivo Wavefront OBJ con su MTL
def convertir_gltf_a_obj(ruta_gltf, carpeta_base_destino):
    try:
        # Obtener piezas geométricas del archivo GLTF
        piezas_lista = leer_datos_gltf(ruta_gltf)

        if not piezas_lista:
            return False

        # Definir carpeta específica con el nombre del modelo
        carpeta_modelo = carpeta_base_destino / ruta_gltf.stem
        carpeta_modelo.mkdir(parents = True, exist_ok = True)

        lineas_obj = [] # Lista de líneas de texto para el archivo OBJ
        lineas_mtl = [] # Lista de líneas de texto para el archivo MTL
        materiales_creados = {} # Registro de materiales para evitar duplicados
        desplazamiento_vertices = 1 # El formato OBJ utiliza índices base 1
        desplazamiento_normales = 1 # Desplazamiento base 1 para vectores normales
        desplazamiento_uvs = 1 # Desplazamiento base 1 para coordenadas UV
        lineas_obj.append(f"mtllib {ruta_gltf.stem}.mtl")

        # Construir bloques de texto por cada pieza
        for idx_pieza, (nombre_pieza, vertices_arr, normales_arr, uvs_arr, indices_arr, props_mat) in enumerate(piezas_lista):
            lineas_obj.append(f"o {nombre_pieza}")
            lineas_obj.append("s 1")
            uri_dif = props_mat["uri_dif"]
            uri_em = props_mat["uri_emissive"]
            nombre_mat = f"mat_{pathlib.Path(uri_dif).stem}" if uri_dif else f"mat_{nombre_pieza}_{idx_pieza}"
            lineas_obj.append(f"usemtl {nombre_mat}")

            # Registrar propiedades del material en archivo MTL
            if nombre_mat not in materiales_creados:
                materiales_creados[nombre_mat] = True
                kd_r, kd_g, kd_b = props_mat["color_dif"]
                ke_r, ke_g, ke_b = props_mat["color_emissive"]
                ns_val = ((1.0 - props_mat["roughness"]) ** 2) * 1000.0
                lineas_mtl.append(f"newmtl {nombre_mat}")
                lineas_mtl.append(f"Kd {kd_r:.6f} {kd_g:.6f} {kd_b:.6f}")
                lineas_mtl.append(f"Ke {ke_r:.6f} {ke_g:.6f} {ke_b:.6f}")
                lineas_mtl.append(f"Ns {ns_val:.6f}")
                lineas_mtl.append(f"Pm {props_mat['metallic']:.6f}")
                lineas_mtl.append(f"Pr {props_mat['roughness']:.6f}")
                lineas_mtl.append("d 1.000000")

                # Copiar textura difusa conservando ruta relativa
                if uri_dif:
                    ruta_relativa_tex = pathlib.Path(uri_dif)
                    ruta_origen_tex = ruta_gltf.parent / ruta_relativa_tex
                    ruta_destino_tex = carpeta_modelo / ruta_relativa_tex

                    if ruta_origen_tex.exists():
                        ruta_destino_tex.parent.mkdir(parents = True, exist_ok = True)
                        shutil.copy2(ruta_origen_tex, ruta_destino_tex)

                    lineas_mtl.append(f"map_Kd {ruta_relativa_tex.as_posix()}")

                # Copiar textura emisiva conservando ruta relativa
                if uri_em:
                    ruta_relativa_em = pathlib.Path(uri_em)
                    ruta_origen_em = ruta_gltf.parent / ruta_relativa_em
                    ruta_destino_em = carpeta_modelo / ruta_relativa_em

                    if ruta_origen_em.exists():
                        ruta_destino_em.parent.mkdir(parents = True, exist_ok = True)
                        shutil.copy2(ruta_origen_em, ruta_destino_em)

                    lineas_mtl.append(f"map_Ke {ruta_relativa_em.as_posix()}")

            # Escribir coordenadas de vértices
            for vert_x, vert_y, vert_z in vertices_arr:
                lineas_obj.append(f"v {vert_x:.6f} {vert_y:.6f} {vert_z:.6f}")

            # Escribir vectores normales de vértices
            for norm_x, norm_y, norm_z in normales_arr:
                lineas_obj.append(f"vn {norm_x:.6f} {norm_y:.6f} {norm_z:.6f}")

            # Escribir coordenadas de textura UV si existen
            tiene_uv_pieza = uvs_arr is not None and len(uvs_arr) > 0

            if tiene_uv_pieza:
                for u_val, v_val in uvs_arr:
                    lineas_obj.append(f"vt {u_val:.6f} {v_val:.6f}")

            # Escribir índices de caras incluyendo normales y UVs
            for idx_0, idx_1, idx_2 in indices_arr:
                v0 = int(idx_0) + desplazamiento_vertices
                v1 = int(idx_1) + desplazamiento_vertices
                v2 = int(idx_2) + desplazamiento_vertices
                vn0 = int(idx_0) + desplazamiento_normales
                vn1 = int(idx_1) + desplazamiento_normales
                vn2 = int(idx_2) + desplazamiento_normales

                if tiene_uv_pieza:
                    uv0 = int(idx_0) + desplazamiento_uvs
                    uv1 = int(idx_1) + desplazamiento_uvs
                    uv2 = int(idx_2) + desplazamiento_uvs
                    lineas_obj.append(f"f {v0}/{uv0}/{vn0} {v1}/{uv1}/{vn1} {v2}/{uv2}/{vn2}")
                else:
                    lineas_obj.append(f"f {v0}//{vn0} {v1}//{vn1} {v2}//{vn2}")

            desplazamiento_vertices += len(vertices_arr)
            desplazamiento_normales += len(normales_arr)

            if tiene_uv_pieza:
                desplazamiento_uvs += len(uvs_arr)

        # Guardar archivo OBJ y archivo MTL
        ruta_obj = carpeta_modelo / f"{ruta_gltf.stem}.obj"

        with ruta_obj.open("w", encoding = "utf-8") as archivo_obj:
            archivo_obj.write("\n".join(lineas_obj) + "\n")

        if lineas_mtl:
            ruta_mtl = carpeta_modelo / f"{ruta_gltf.stem}.mtl"

            with ruta_mtl.open("w", encoding = "utf-8") as archivo_mtl:
                archivo_mtl.write("\n".join(lineas_mtl) + "\n")

        return True

    except Exception as e:
        return False

# Genera y guarda un archivo GLTF 2.0 válido conservando las propiedades de material y texturas
def convertir_obj_a_gltf(ruta_obj, carpeta_base_destino):
    try:
        # Extraer vértices, normales, UVs, objetos y propiedades de material del OBJ
        vertices_globales, normales_globales, uvs_globales, objetos_dict, materiales_obj, materiales_mtl = leer_datos_obj(ruta_obj)

        if not vertices_globales or not objetos_dict:
            return False

        # Definir carpeta específica con el nombre del modelo
        nombre_limpio = ruta_obj.stem
        carpeta_modelo = carpeta_base_destino / nombre_limpio
        carpeta_modelo.mkdir(parents = True, exist_ok = True)
        nombre_bin = f"{nombre_limpio}.bin"
        ruta_gltf = carpeta_modelo / f"{nombre_limpio}.gltf"
        ruta_bin = carpeta_modelo / nombre_bin

        # Inicializar estructura base GLTF 2.0 siguiendo especificación estándar
        gltf = {"asset": {"version": "2.0", "generator": "OBJ to GLTF Converter"}, "scene": 0, "scenes": [{"name": nombre_limpio, "nodes": []}], "nodes": [], "meshes": [], "materials": [], "textures": [], "images": [], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}], "buffers": [], "bufferViews": [], "accessors": []}
        bin_buffer = bytearray() # Búfer binario continuo para archivo .bin

        # Agrega un bufferView al GLTF con alineación obligatoria de 4 bytes
        def agregar_buffer_view(datos_bytes, target = None):
            while len(bin_buffer) % 4 != 0:
                bin_buffer.append(0x00)

            byte_offset = len(bin_buffer)
            bin_buffer.extend(datos_bytes)
            bv = {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(datos_bytes)}

            if target is not None:
                bv["target"] = target

            gltf["bufferViews"].append(bv)
            return len(gltf["bufferViews"]) - 1

        # Agrega un accessor al GLTF con metadatos opcionales de min y max
        def agregar_accessor(bv_idx, component_type, count, acc_type, min_vals = None, max_vals = None):
            acc = {"bufferView": bv_idx, "byteOffset": 0, "componentType": component_type, "count": count, "type": acc_type}

            if min_vals is not None:
                acc["min"] = min_vals

            if max_vals is not None:
                acc["max"] = max_vals

            gltf["accessors"].append(acc)
            return len(gltf["accessors"]) - 1

        # Construir tablas de imágenes, texturas y materiales conservando propiedades MTL
        mapa_mat_gltf = {}

        for nombre_mat, props_mtl in materiales_mtl.items():
            kd_r, kd_g, kd_b = props_mtl["Kd"]

            # Evitar oscurecimiento cuando el MTL tiene Kd negro (0, 0, 0) junto a textura difusa
            if props_mtl["map_Kd"] and kd_r == 0.0 and kd_g == 0.0 and kd_b == 0.0:
                kd_r, kd_g, kd_b = 1.0, 1.0, 1.0

            pbr = {"baseColorFactor": [kd_r, kd_g, kd_b, props_mtl["d"]], "metallicFactor": props_mtl["Pm"], "roughnessFactor": props_mtl["Pr"]}

            if props_mtl["map_Kd"]:
                ruta_relativa_tex = pathlib.Path(props_mtl["map_Kd"])
                ruta_origen_tex = ruta_obj.parent / ruta_relativa_tex
                ruta_destino_tex = carpeta_modelo / ruta_relativa_tex

                if ruta_origen_tex.exists():
                    ruta_destino_tex.parent.mkdir(parents = True, exist_ok = True)
                    shutil.copy2(ruta_origen_tex, ruta_destino_tex)

                img_idx = len(gltf["images"])
                gltf["images"].append({"name": ruta_relativa_tex.stem, "uri": ruta_relativa_tex.as_posix()})
                tex_idx = len(gltf["textures"])
                gltf["textures"].append({"sampler": 0, "source": img_idx})
                pbr["baseColorTexture"] = {"index": tex_idx}

            mat_gltf = {"name": nombre_mat, "pbrMetallicRoughness": pbr, "doubleSided": True}

            if props_mtl["d"] < 1.0:
                mat_gltf["alphaMode"] = "BLEND"

            if props_mtl["map_Ke"]:
                ruta_relativa_em = pathlib.Path(props_mtl["map_Ke"])
                ruta_origen_em = ruta_obj.parent / ruta_relativa_em
                ruta_destino_em = carpeta_modelo / ruta_relativa_em

                if ruta_origen_em.exists():
                    ruta_destino_em.parent.mkdir(parents = True, exist_ok = True)
                    shutil.copy2(ruta_origen_em, ruta_destino_em)

                img_em_idx = len(gltf["images"])
                gltf["images"].append({"name": ruta_relativa_em.stem, "uri": ruta_relativa_em.as_posix()})
                tex_em_idx = len(gltf["textures"])
                gltf["textures"].append({"sampler": 0, "source": img_em_idx})
                mat_gltf["emissiveTexture"] = {"index": tex_em_idx}
                mat_gltf["emissiveFactor"] = [1.0, 1.0, 1.0]

            elif any(c > 0.0 for c in props_mtl["Ke"]):
                mat_gltf["emissiveFactor"] = props_mtl["Ke"]

            mapa_mat_gltf[nombre_mat] = len(gltf["materials"])
            gltf["materials"].append(mat_gltf)

        # Obtiene el índice GLTF de un material o crea uno neutro por defecto
        def obtener_indice_material(nombre_mat):
            if nombre_mat and nombre_mat in mapa_mat_gltf:
                return mapa_mat_gltf[nombre_mat]

            clave_mat = nombre_mat if nombre_mat else "DefaultMaterial"

            if clave_mat in mapa_mat_gltf:
                return mapa_mat_gltf[clave_mat]

            idx_fallback = len(gltf["materials"])
            gltf["materials"].append({"name": clave_mat, "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0}, "doubleSided": True})
            mapa_mat_gltf[clave_mat] = idx_fallback
            return idx_fallback

        max_v = len(vertices_globales)
        max_vt = len(uvs_globales)
        max_vn = len(normales_globales)

        # Construir meshes y nodos independientes por cada objeto con sus propios accessors
        for nombre_objeto, lista_tris in objetos_dict.items():
            if not lista_tris:
                continue

            mapa_vertices_unicos = {}
            pos_list = []
            norm_list = []
            uv_list = []
            indices_list = []
            tiene_normales = False
            tiene_uvs = False

            # Filtrar triángulos degenerados y construir vértices únicos por objeto
            for v1, v2, v3 in lista_tris:
                if v1[0] == v2[0] or v2[0] == v3[0] or v1[0] == v3[0]:
                    continue

                if not (0 <= v1[0] < max_v and 0 <= v2[0] < max_v and 0 <= v3[0] < max_v):
                    continue

                tri_indices = []

                for v_i, t_i, n_i in (v1, v2, v3):
                    t_ok = t_i if (t_i is not None and 0 <= t_i < max_vt) else None
                    n_ok = n_i if (n_i is not None and 0 <= n_i < max_vn) else None
                    clave_vert = (v_i, t_ok, n_ok)
                    idx_unico = mapa_vertices_unicos.get(clave_vert)

                    if idx_unico is None:
                        idx_unico = len(pos_list)
                        mapa_vertices_unicos[clave_vert] = idx_unico
                        vx, vy, vz = vertices_globales[v_i]
                        pos_list.append((vx if math.isfinite(vx) else 0.0, vy if math.isfinite(vy) else 0.0, vz if math.isfinite(vz) else 0.0))

                        if n_ok is not None:
                            tiene_normales = True
                            nx, ny, nz = normales_globales[n_ok]
                            nx_ok = nx if math.isfinite(nx) else 0.0
                            ny_ok = ny if math.isfinite(ny) else 1.0
                            nz_ok = nz if math.isfinite(nz) else 0.0
                            norm_list.append((nx_ok, ny_ok, nz_ok))
                        else:
                            norm_list.append((0.0, 1.0, 0.0))

                        if t_ok is not None:
                            tiene_uvs = True
                            u_val, v_val = uvs_globales[t_ok]
                            u_ok = u_val if math.isfinite(u_val) else 0.0
                            v_ok = v_val if math.isfinite(v_val) else 0.0
                            uv_list.append((u_ok, v_ok))
                        else:
                            uv_list.append((0.0, 0.0))

                    tri_indices.append(idx_unico)

                indices_list.extend(tri_indices)

            if not indices_list or not pos_list:
                continue

            # Calcular normales suaves si el OBJ no contenía vectores normales
            arr_pos = numpy.array(pos_list, dtype = numpy.float32)

            if not tiene_normales:
                arr_idx_temp = numpy.array(indices_list, dtype = numpy.uint32).reshape((-1, 3))
                arr_norm = calcular_normales_suaves(arr_pos, arr_idx_temp)
            else:
                arr_norm = numpy.array(norm_list, dtype = numpy.float32)

            magnitudes_norm = numpy.linalg.norm(arr_norm, axis = 1, keepdims = True)
            magnitudes_norm[magnitudes_norm == 0] = 1.0
            arr_norm = arr_norm / magnitudes_norm

            # Registrar posiciones, normales, UVs e índices de la primitiva actual
            min_pos = [float(x) for x in arr_pos.min(axis = 0)]
            max_pos = [float(x) for x in arr_pos.max(axis = 0)]
            bv_pos = agregar_buffer_view(arr_pos.tobytes(), target = 34962)
            acc_pos = agregar_accessor(bv_pos, 5126, len(pos_list), "VEC3", min_pos, max_pos)
            bv_norm = agregar_buffer_view(arr_norm.tobytes(), target = 34962)
            acc_norm = agregar_accessor(bv_norm, 5126, len(pos_list), "VEC3")
            atributos_prim = {"POSITION": acc_pos, "NORMAL": acc_norm}

            if tiene_uvs:
                arr_uv = numpy.array(uv_list, dtype = numpy.float32)
                bv_uv = agregar_buffer_view(arr_uv.tobytes(), target = 34962)
                acc_uv = agregar_accessor(bv_uv, 5126, len(uv_list), "VEC2")
                atributos_prim["TEXCOORD_0"] = acc_uv

            arr_idx = numpy.array(indices_list, dtype = numpy.uint32)
            bv_idx = agregar_buffer_view(arr_idx.tobytes(), target = 34963)
            acc_idx = agregar_accessor(bv_idx, 5125, len(indices_list), "SCALAR")
            nombre_mat_obj = materiales_obj.get(nombre_objeto)
            primitivas_gltf = [{"attributes": atributos_prim, "indices": acc_idx, "material": obtener_indice_material(nombre_mat_obj), "mode": 4}]
            mesh_idx = len(gltf["meshes"])
            gltf["meshes"].append({"name": nombre_objeto, "primitives": primitivas_gltf})
            node_idx = len(gltf["nodes"])
            gltf["nodes"].append({"name": nombre_objeto, "mesh": mesh_idx})
            gltf["scenes"][0]["nodes"].append(node_idx)

        if not gltf["meshes"]:
            return False

        # Limpiar secciones vacías para cumplir estrictamente el esquema GLTF 2.0
        if not gltf["textures"]:
            del gltf["textures"]
            del gltf["images"]
            del gltf["samplers"]

        if not gltf["materials"]:
            del gltf["materials"]

        while len(bin_buffer) % 4 != 0:
            bin_buffer.append(0x00)

        # Guardar archivo .bin y archivo .gltf con indentación limpia
        gltf["buffers"].append({"uri": nombre_bin, "byteLength": len(bin_buffer)})

        with ruta_bin.open("wb") as archivo_bin:
            archivo_bin.write(bin_buffer)

        with ruta_gltf.open("w", encoding = "utf-8") as archivo_gltf:
            json.dump(gltf, archivo_gltf, indent = 2)

        return True

    except Exception as e:
        return False

# Procesa recursivamente los archivos del directorio según la opción elegida
def procesar_directorio(directorio_entrada, opcion_conversion):
    contador_modelos = 0 # Contador de archivos convertidos exitosamente
    ruta_origen = pathlib.Path(directorio_entrada) # Ruta del directorio de entrada

    # Mostrar separador visual de inicio
    print("-" * 36)

    # Ejecutar conversión recursiva de GLTF a OBJ
    if opcion_conversion == "1":
        for archivo_iter in ruta_origen.rglob("*.gltf"):
            if archivo_iter.is_file():
                if convertir_gltf_a_obj(archivo_iter, carpeta_salida_obj):
                    print(f"{archivo_iter.stem}.obj")
                    contador_modelos += 1

    # Ejecutar conversión recursiva de OBJ a GLTF
    elif opcion_conversion == "2":
        for archivo_iter in ruta_origen.rglob("*.obj"):
            if archivo_iter.is_file():
                if convertir_obj_a_gltf(archivo_iter, carpeta_salida_gltf):
                    print(f"{archivo_iter.stem}.gltf")
                    contador_modelos += 1

    # Mostrar mensaje si no se procesaron archivos
    if contador_modelos == 0:
        print("No files processed")

    # Mostrar separador visual de cierre
    print("-" * 36 + "\n")

# PUNTO DE PARTIDA
while True:
    # Solicitar modo de conversión
    while True:
        opcion_usuario = input("Enter option ([1] GLTF -> OBJ, [2] OBJ -> GLTF): ").strip()

        # Validar opción ingresada
        if opcion_usuario in ("1", "2"):
            break

        print("Wrong option\n")

    # Solicitar directorio de entrada
    while True:
        directorio_entrada = input("Enter directory: ").strip('"\'')

        # Validar existencia del directorio
        if not pathlib.Path(directorio_entrada).exists():
            print("Wrong directory\n")
        else:
            break

    # Ejecutar procesamiento de archivos
    procesar_directorio(directorio_entrada, opcion_usuario)
