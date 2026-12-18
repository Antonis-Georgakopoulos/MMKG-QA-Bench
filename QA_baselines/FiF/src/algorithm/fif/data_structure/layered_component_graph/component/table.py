
import os
import re
import json
from typing import List, Dict

from src.algorithm.fif.data_structure.layered_component_graph.component._component import Component
from src.algorithm.fif.utils.constants import EmbeddingMode

REFS = "refs"


class Table(Component):
    
    
    def __init__(self, 
        docname: str,
        cid: str, 
        document_title: str, 
        hierarchy_dict: dict, 
        raw_component: dict,
        images_dir: str = "",
        image_summaries_dir: str = ""
    ):

        super().__init__(
            docname = docname, 
            cid = cid, 
            document_title = document_title, 
            hierarchy_dict = hierarchy_dict, 
            raw_component = raw_component
        )
        
        self._images_dir = images_dir
        self._image_summaries_dir = image_summaries_dir
        
        return 


    def serialize(self, mode: List[str]) -> Dict:
        """
        mode: e.g. ["image","summary"]
        Returns:
        {
          "id": [document_title, component_id],
          "target": {
            "text": "<table text…> <Image 1> foo.png summary1 [SEP] <Image 2> …",
            "images": [abs_path1, abs_path2, …]
          }
        }
        """

        # 1) gather image filepaths as we serialize rows
        in_table_image_filepaths: List[str] = []

        # 2) serialize header
        serialized_text = (
            f"{self._doctitle} [SEP] "
            f"{self.get_serialized_hierarchy_path()} [SEP] "
        )
        header_imgs: List[int] = []
        if self._raw_component["table"]:
            hdr_txt, hdr_imgs = self.serialize_row(
                self._raw_component["table"][0],
                self._raw_component,
                in_table_image_filepaths
            )
            serialized_text += hdr_txt + " [SEP] "

        # 3) serialize remaining rows
        for row in self._raw_component["table"][1:]:
            row_txt, _row_imgs = self.serialize_row(
                row,
                self._raw_component,
                in_table_image_filepaths
            )
            serialized_text += row_txt + " [SEP] "

        # 4) build raw summaries per mode
        image_reprs: Dict[str, List[str]] = {}
        if EmbeddingMode.SUMMARY.value in mode:
            image_reprs[EmbeddingMode.SUMMARY.value] = [
                self._get_image_summary(fn)
                for fn in in_table_image_filepaths
            ]

        # 5) build the final image‐summary lines
        #    each entry: "<Image i> basename [summary]"  
        image_summaries: List[str] = []
        for idx, img_path in enumerate(in_table_image_filepaths):
            parts = [f"<Image {idx+1}>"]
            if EmbeddingMode.IMAGE.value in mode:
                parts.append(os.path.basename(img_path))
            if EmbeddingMode.SUMMARY.value in mode:
                summ = image_reprs[EmbeddingMode.SUMMARY.value][idx]
                if summ:
                    parts.append(summ)
            # join and append a SEP
            image_summaries.append(" ".join(parts) + " [SEP] ")

        # 6) append **all** image_summaries after the table text
        for img_line in image_summaries:
            serialized_text += img_line

        # 7) final clean‐up
        serialized_text = serialized_text.replace("\n", " ")

        if EmbeddingMode.IMAGE.value not in mode:
            in_table_image_filepaths = []

        # 8) return single object
        something = {
            "id": [self._docpath, self._cid],
            "target": {
                "text":   serialized_text,
                "images": in_table_image_filepaths
            }
        }
        
        return something 



    def serialize_row(self, row, table_component, in_table_image_filepaths):
        new_images = []
        serialized_row = ""
        for cell in row:
            if "ref" in cell:
                serialized_cell, new_image = self.serialize_cell(table_component[REFS][str(cell["ref"])], in_table_image_filepaths)
            else:
                serialized_cell, new_image = self.serialize_cell(cell, in_table_image_filepaths)
            # Truncate any whitespaces in the rear of serialized_cell
            serialized_cell = serialized_cell.rstrip()
            # Also in the front
            serialized_cell = serialized_cell.lstrip()
            serialized_row += serialized_cell + ", "
            if new_image:
                new_images.append(new_image - 1)
        return serialized_row[:-2], new_images

    
    def serialize_cell(self, cell, in_table_image_filepaths):
        serialized_cell = ""

        new_image = None

        if "text" in cell:
            serialized_cell += cell["text"]

        if "image" in cell and "filename" in cell["image"] and cell["image"]["filename"] != None:
            # image_filename = cell["image"]["filename"]
            # image_filepath = self._get_image_abs_path(image_filename)    
            raw = cell["image"]["filename"]
            image_filename = self._normalize_image_filename(raw)
            image_filepath = self._get_image_abs_path(image_filename) if image_filename else None
            
            if image_filepath is None:
                pass
            elif image_filepath not in in_table_image_filepaths:
                in_table_image_filepaths.append(image_filepath)
                image_idx = in_table_image_filepaths.index(image_filepath) + 1
                new_image = image_idx
            else:
                image_idx = in_table_image_filepaths.index(image_filepath) + 1
                
            if image_filepath is not None:
                serialized_cell += f" <Image {image_idx}> "

        serialized_cell = re.sub(r'\s*,\s*', ' , ', serialized_cell)

        return serialized_cell, new_image
    




    
    def serialize_into_prompt(self, next_image_idx: int):
        """
        Serialize the table for the MLLM prompt *but* include **only the
        very first image** encountered in reading order.  All subsequent
        images are ignored (no <Image …> token, no path returned, no index
        increment).

        Returns
        -------
        serialized_table : str
        image_paths      : list[str]   # at most one item
        next_image_idx   : int         # incremented by 1 iff an image was used
        """

        # ──────────────────────────────────────────────────────────
        # Helper: serialise one cell while respecting “first-image only”.
        # ──────────────────────────────────────────────────────────
        def serialize_cell(cell, first_img_taken, first_img_path,
                           cur_image_idx) -> tuple[str, bool, str, int]:
            """
            Parameters
            ----------
            cell             : dict            - raw cell JSON
            first_img_taken  : bool            - already used an image?
            first_img_path   : str | None      - that image's path if any
            cur_image_idx    : int             - next_image_idx to use

            Returns
            -------
            serialized_cell  : str             - text (may include <Image k>)
            first_img_taken  : bool            - updated flag
            first_img_path   : str | None      - updated path
            cur_image_idx    : int             - updated next idx
            """
            ser = ""

            # 1) image (only if first one)
            # if (
            #     not first_img_taken
            #     and "image" in cell
            #     and "filename" in cell["image"]
            #     and cell["image"]["filename"] is not None
            # ):
            #     img_filename = cell["image"]["filename"]
            #     img_path = self._get_image_abs_path(img_filename)
            #     if img_path:                                  # valid path
            #         ser += f"<Image {cur_image_idx}>"
            #         first_img_taken = True
            #         first_img_path = img_path
            #         cur_image_idx += 1       # advance only for the first img
            if (
                not first_img_taken
                and "image" in cell
                and "filename" in cell["image"]
                and cell["image"]["filename"] is not None
            ):
                raw = cell["image"]["filename"]
                img_filename = self._normalize_image_filename(raw)
                img_path = self._get_image_abs_path(img_filename) if img_filename else None
                if img_path:
                    ser += f"<Image {cur_image_idx}>"
                    first_img_taken = True
                    first_img_path = img_path
                    cur_image_idx += 1

            # 2) text (if any)
            if "text" in cell and cell["text"]:
                if ser:                             # need comma separator
                    ser += ", "
                ser += cell["text"]

            # normalise spaces around commas
            ser = re.sub(r'\s*,\s*', ' , ', ser)
            return ser, first_img_taken, first_img_path, cur_image_idx
        # ──────────────────────────────────────────────────────────

        title          = self.get_doctitle()
        parent_section = self.get_serialized_hierarchy_path()
        tbl            = self._raw_component

        serialized_table  = []
        image_paths       = []          # will stay empty or 1-length
        first_img_taken   = False
        first_img_path    = None
        cur_idx           = next_image_idx

        serialized_table.append("/*")
        serialized_table.append("[Table]")
        serialized_table.append(f"Title: {title}")
        serialized_table.append(f"Section: {parent_section}\n")

        # walk rows
        for row in tbl["table"]:
            row_ser_parts = []
            for cell in row:
                if "ref" in cell:
                    cell = tbl["refs"][str(cell["ref"])]
                cell_ser, first_img_taken, first_img_path, cur_idx = serialize_cell(
                    cell, first_img_taken, first_img_path, cur_idx
                )
                row_ser_parts.append(cell_ser)
            serialized_table.append(" | ".join(row_ser_parts))
        serialized_table.append("*/\n")

        # record the single image (if any)
        if first_img_path:
            image_paths.append(first_img_path)

        # build final string
        final_str = "\n".join(serialized_table) + "\n"

        return final_str, image_paths, cur_idx

    
    
    
    
    
    def get_hyperlinked_filenames(self):
        
        refs = self._raw_component.get(REFS, {})
        table = self._raw_component.get("table", [])
        
        edges = []
        for row in table:
            for cell in row:
                if "ref" in cell:
                    cell = refs[str(cell["ref"])]
                
                if "edges" not in cell:
                    continue
                for edge_obj in cell["edges"]:
                    edges.append(edge_obj["edge"])
        
        return list(set(edges))
    
    
    
    def _normalize_image_filename(self, x):
        if isinstance(x, (list, tuple)):
            for v in x:
                if isinstance(v, str):
                    return v
            return None
        return x if isinstance(x, str) else None
                    
        
        
        
    
    
    
    
    
if __name__ == "__main__":
    
    TARGET_PATH = "/abs/path/to/omdr_mountspace/datasets/_01_multimodalqa/multimodal_documents/dev/2017_Major_League_Baseball_season.json"
    
    with open(TARGET_PATH, "r") as f:
        json_data = json.load(f)
        
    target_table_component = json_data["table"]["t_1"]
    
    table = Table(
        docname            = TARGET_PATH,     
        document_title      = json_data["title"],
        hierarchy_dict      = json_data["hierarchy"],
        cid        = "t_1",
        raw_component    = target_table_component,
        images_dir          = "/abs/path/to/omdr_mountspace/datasets/_01_multimodalqa/image_components/dev",
        image_summaries_dir = "/abs/path/to/omdr_mountspace/datasets/_01_multimodalqa/image_summaries/dev"
    )
    
    outputs = table.serialize(mode = ["image", "summary"])
    
    print(json.dumps(outputs, indent = 4))
    
    with open("check.json", "w") as f:
        json.dump(outputs, f, indent = 4)