import React, { useState, useEffect, useRef } from 'react';
import { Upload } from 'lucide-react';

export default function ImageUpload({ label, onImageSelect, preview }) {
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef(null);

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setIsDragging(true);
    } else if (e.type === 'dragleave') {
      setIsDragging(false);
    }
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFile(e.dataTransfer.files[0]);
    }
  };

  const handleChange = (e) => {
    e.preventDefault();
    if (e.target.files && e.target.files[0]) {
      handleFile(e.target.files[0]);
    }
  };

  const handleFile = (file) => {
    const validTypes = ['image/jpeg', 'image/png', 'image/tiff'];
    if (!validTypes.includes(file.type) && !file.name.endsWith('.tif') && !file.name.endsWith('.tiff')) {
      alert('Please upload a PNG, JPG, or TIFF image.');
      return;
    }
    
    // Check rough size before allowing it (60MP guard happens on backend, this is just for UX)
    if (file.size > 50 * 1024 * 1024) {
      alert('File is too large. Maximum size is 50MB.');
      return;
    }
    
    const url = URL.createObjectURL(file);
    onImageSelect(file, url);
  };

  return (
    <div className="flex flex-col gap-2">
      <span className="text-sm font-semibold text-gray-700 uppercase tracking-wider">{label}</span>
      <div
        className={`relative w-full aspect-square md:aspect-[4/3] rounded-xl border-2 border-dashed transition-all duration-200 overflow-hidden flex flex-col items-center justify-center bg-white/50 backdrop-blur-sm ${
          isDragging ? 'border-blue-500 bg-blue-50' : 'border-gray-300 hover:border-gray-400'
        }`}
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="image/png, image/jpeg, image/tiff, .tif, .tiff"
          className="hidden"
          onChange={handleChange}
        />
        
        {preview ? (
          <img src={preview} alt={label} className="w-full h-full object-cover" />
        ) : (
          <div className="flex flex-col items-center p-6 text-center cursor-pointer">
            <div className="w-12 h-12 bg-blue-50 text-blue-500 rounded-full flex items-center justify-center mb-4">
              <Upload size={24} />
            </div>
            <p className="text-gray-700 font-medium mb-1">Click or drag image to upload</p>
            <p className="text-xs text-gray-500">PNG, JPG, TIFF (Max 2048px)</p>
          </div>
        )}
      </div>
    </div>
  );
}
